"""Walker-delta / Walker-star / multi-shell constellation generator (our constellation designer).

Notation ``i: T/P/F`` (inclination, total satellites, planes, relative phasing). Orbits are
circular and propagated with two-body motion plus J2 secular drift of RAAN and argument of
latitude, in a quasi-inertial true-of-date frame that is rotated to ITRS with GMST (the same
TEME-like convention as SGP4). This is the right fidelity for coverage/DOP design studies
(brief Section 9.2); Orekit/numerical truth orbits come in Week 6.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import J2, MU_E, SECONDS_PER_DAY, WGS84_A
from leo_pnt.core.frames import teme_to_itrs
from leo_pnt.core.time import TimeScale, TimeTag, UtcGrid
from leo_pnt.core.types import EphemerisSource

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class WalkerShell:
    inclination_deg: float
    total: int
    planes: int
    phasing: int
    altitude_m: float
    pattern: Literal["delta", "star"] = "delta"
    raan_offset_deg: float = 0.0
    phase_offset_deg: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.total <= 0 or self.planes <= 0 or self.total % self.planes:
            raise ValueError("total must be a positive multiple of planes")
        if not 0 <= self.phasing < self.planes:
            raise ValueError("phasing F must satisfy 0 <= F < P")

    @property
    def per_plane(self) -> int:
        return self.total // self.planes

    @property
    def label(self) -> str:
        return self.name or (
            f"{self.inclination_deg:g}deg:{self.total}/{self.planes}/{self.phasing}"
            f"@{self.altitude_m / 1e3:g}km"
        )


@dataclass(frozen=True)
class CircularElements:
    """Mean circular elements at the constellation epoch (angles in radians)."""

    a_m: float
    inc_rad: float
    raan_rad: float
    arglat_rad: float  # argument of latitude u = omega + M


def shell_elements(shell: WalkerShell) -> list[CircularElements]:
    a = WGS84_A + shell.altitude_m
    inc = math.radians(shell.inclination_deg)
    spread = 360.0 if shell.pattern == "delta" else 180.0
    out: list[CircularElements] = []
    for k in range(shell.planes):
        raan = math.radians(shell.raan_offset_deg + k * spread / shell.planes)
        for j in range(shell.per_plane):
            u = math.radians(
                shell.phase_offset_deg + j * 360.0 / shell.per_plane + k * shell.phasing * 360.0 / shell.total
            )
            out.append(CircularElements(a, inc, raan, u))
    return out


def j2_rates(a_m: float, inc_rad: float) -> tuple[float, float]:
    """Secular (RAAN rate, argument-of-latitude rate) [rad/s] for a circular orbit with J2."""
    n = math.sqrt(MU_E / a_m**3)
    k = J2 * (WGS84_A / a_m) ** 2
    c = math.cos(inc_rad)
    raan_dot = -1.5 * n * k * c
    u_dot = n * (1.0 + 0.75 * k * (8.0 * c * c - 2.0))
    return raan_dot, u_dot


@dataclass(frozen=True)
class WalkerConstellation:
    """One or more Walker shells sharing an epoch; implements ``EphemerisSet``."""

    shells: tuple[WalkerShell, ...]
    epoch: TimeTag
    j2: bool = True
    _elements: tuple[CircularElements, ...] = field(init=False, repr=False)
    _ids: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        els: list[CircularElements] = []
        ids: list[str] = []
        for s_i, sh in enumerate(self.shells):
            e = shell_elements(sh)
            els += e
            ids += [f"S{s_i}-P{k // sh.per_plane:02d}-{k % sh.per_plane:02d}" for k in range(len(e))]
        object.__setattr__(self, "_elements", tuple(els))
        object.__setattr__(self, "_ids", tuple(ids))

    @classmethod
    def from_shells(
        cls, shells: Sequence[WalkerShell], epoch: TimeTag, j2: bool = True
    ) -> WalkerConstellation:
        return cls(tuple(shells), epoch, j2)

    @property
    def sat_ids(self) -> tuple[str, ...]:
        return self._ids

    @property
    def source(self) -> EphemerisSource:
        return EphemerisSource.SIMULATED_TRUTH

    def __len__(self) -> int:
        return len(self._elements)

    def eci(self, dt_s: F64) -> tuple[F64, F64]:
        """Quasi-inertial position/velocity, (n_sat, n_time, 3), at seconds since epoch."""
        a = np.array([e.a_m for e in self._elements])[:, None]
        inc = np.array([e.inc_rad for e in self._elements])[:, None]
        raan0 = np.array([e.raan_rad for e in self._elements])[:, None]
        u0 = np.array([e.arglat_rad for e in self._elements])[:, None]
        rates = [
            j2_rates(e.a_m, e.inc_rad) if self.j2 else (0.0, math.sqrt(MU_E / e.a_m**3))
            for e in self._elements
        ]
        raan_dot = np.array([r[0] for r in rates])[:, None]
        u_dot = np.array([r[1] for r in rates])[:, None]
        t = np.asarray(dt_s, dtype=np.float64)[None, :]
        raan = raan0 + raan_dot * t
        u = u0 + u_dot * t
        cu, su, co, so, ci, si = np.cos(u), np.sin(u), np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc)
        x = a * (co * cu - so * su * ci)
        y = a * (so * cu + co * su * ci)
        z = a * (su * si)
        # velocity: d/dt of the above (u and raan both drift)
        vx = a * (-co * su * u_dot - so * cu * ci * u_dot) + a * raan_dot * (-so * cu - co * su * ci)
        vy = a * (-so * su * u_dot + co * cu * ci * u_dot) + a * raan_dot * (co * cu - so * su * ci)
        vz = a * cu * si * u_dot
        return np.stack([x, y, z], -1), np.stack([vx, vy, vz], -1)

    def itrs(self, grid: UtcGrid) -> tuple[F64, F64]:
        jd0, fr0 = self.epoch.to_scale(TimeScale.UTC).jd_split()
        dt = ((grid.jd - jd0) + (grid.fr - fr0)) * SECONDS_PER_DAY
        r, v = self.eci(dt)
        t = grid.to_skyfield()
        jd_ut1 = np.asarray(t.whole, dtype=np.float64) * np.ones(len(grid))
        fr_ut1 = np.asarray(t.ut1_fraction, dtype=np.float64) * np.ones(len(grid))
        return teme_to_itrs(r, v, jd_ut1[None, :], fr_ut1[None, :])
