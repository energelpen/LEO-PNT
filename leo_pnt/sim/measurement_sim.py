"""Truth -> observation streams (Doppler, Doppler rate, pseudorange) for any constellation.

The simulator works on columnar :class:`ObservationBatch` arrays (fast Monte Carlo) and can
convert to/from the canonical :class:`~leo_pnt.core.types.Observation` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from leo_pnt.channel.doppler import doppler_hz, doppler_rate_hz_s, range_rate
from leo_pnt.channel.geometry import look_angles
from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_geodetic
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import GeodeticPosition, Observation, ObsKind
from leo_pnt.orbits.provider import EphemerisSet

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

KINDS: tuple[ObsKind, ...] = tuple(ObsKind)
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}


@dataclass(frozen=True)
class ObservationBatch:
    """Columnar observations; row ``i`` refers to ``sat_ids[sat[i]]`` at ``start + t_s[i]``."""

    start: TimeTag
    t_s: F64
    t_idx: I64  # index into ``epochs_s`` (unique epochs)
    epochs_s: F64
    sat: I64
    kind: I64
    value: F64
    sigma: F64
    carrier_hz: F64
    frontend: I64
    sat_ids: tuple[str, ...]
    constellations: tuple[str, ...]  # per satellite
    frontends: tuple[str, ...]
    cn0_dbhz: F64 | None = None
    elevation_rad: F64 | None = None

    def __len__(self) -> int:
        return int(self.value.size)

    def select(self, mask: NDArray[np.bool_]) -> ObservationBatch:
        def pick(a: F64 | None) -> F64 | None:
            return None if a is None else a[mask]

        return ObservationBatch(
            self.start,
            self.t_s[mask],
            self.t_idx[mask],
            self.epochs_s,
            self.sat[mask],
            self.kind[mask],
            self.value[mask],
            self.sigma[mask],
            self.carrier_hz[mask],
            self.frontend[mask],
            self.sat_ids,
            self.constellations,
            self.frontends,
            pick(self.cn0_dbhz),
            pick(self.elevation_rad),
        )

    def with_values(self, value: F64) -> ObservationBatch:
        return ObservationBatch(
            self.start,
            self.t_s,
            self.t_idx,
            self.epochs_s,
            self.sat,
            self.kind,
            value,
            self.sigma,
            self.carrier_hz,
            self.frontend,
            self.sat_ids,
            self.constellations,
            self.frontends,
            self.cn0_dbhz,
            self.elevation_rad,
        )

    def grid(self) -> UtcGrid:
        return UtcGrid.from_offsets(self.start, self.epochs_s)

    def to_observations(self) -> list[Observation]:
        out = []
        for i in range(len(self)):
            s = int(self.sat[i])
            meta = {} if self.elevation_rad is None else {"elevation_rad": float(self.elevation_rad[i])}
            out.append(
                Observation(
                    self.start.add_seconds(float(self.t_s[i])),
                    self.sat_ids[s],
                    self.constellations[s],
                    KINDS[int(self.kind[i])],
                    float(self.value[i]),
                    float(self.sigma[i]),
                    float(self.carrier_hz[i]),
                    self.frontends[int(self.frontend[i])],
                    None if self.cn0_dbhz is None else float(self.cn0_dbhz[i]),
                    meta,
                )
            )
        return out

    @classmethod
    def from_observations(cls, obs: Sequence[Observation], start: TimeTag | None = None) -> ObservationBatch:
        if not obs:
            raise ValueError("no observations")
        t0 = start or min(obs, key=lambda o: o.t_rx.seconds_since(obs[0].t_rx)).t_rx
        sats = sorted({(o.sat_id, o.constellation) for o in obs})
        sat_ix = {s[0]: i for i, s in enumerate(sats)}
        fes = sorted({o.frontend_id for o in obs})
        fe_ix = {f: i for i, f in enumerate(fes)}
        t = np.array([o.t_rx.seconds_since(t0) for o in obs])
        epochs, t_idx = np.unique(np.round(t, 6), return_inverse=True)
        cn0 = np.array([np.nan if o.cn0_dbhz is None else o.cn0_dbhz for o in obs])
        return cls(
            t0,
            t,
            t_idx.astype(np.int64),
            epochs,
            np.array([sat_ix[o.sat_id] for o in obs], dtype=np.int64),
            np.array([KIND_INDEX[o.kind] for o in obs], dtype=np.int64),
            np.array([o.value for o in obs]),
            np.array([o.sigma for o in obs]),
            np.array([o.carrier_hz for o in obs]),
            np.array([fe_ix[o.frontend_id] for o in obs], dtype=np.int64),
            tuple(s[0] for s in sats),
            tuple(s[1] for s in sats),
            tuple(fes),
            cn0,
        )


@dataclass(frozen=True)
class SignalGroup:
    """One constellation/signal as seen by one RF front end."""

    name: str
    ephemeris: EphemerisSet
    carrier_hz: float
    kinds: tuple[ObsKind, ...]
    sigmas: dict[ObsKind, float]
    frontend: str = "rf0"
    min_elevation_rad: float = np.deg2rad(10.0)


@dataclass(frozen=True)
class ReceiverTruth:
    """Receiver truth on the simulation grid (ECEF), plus per-front-end clock drifts."""

    pos_m: F64  # (n_t, 3)
    vel_mps: F64  # (n_t, 3)
    clock_bias_s: F64  # (n_t,)
    clock_drift: F64  # (n_t,) fractional frequency
    frontend_lo_offset: dict[str, float] = field(default_factory=dict)  # extra fractional LO error

    @classmethod
    def static(
        cls, site_ecef_m: F64, n_t: int, drift: float = 0.0, bias0: float = 0.0, t_s: F64 | None = None
    ) -> ReceiverTruth:
        t = np.zeros(n_t) if t_s is None else np.asarray(t_s)
        return cls(np.tile(site_ecef_m, (n_t, 1)), np.zeros((n_t, 3)), bias0 + drift * t, np.full(n_t, drift))


@dataclass(frozen=True)
class SimGeometry:
    """Noise-free truth observables (computed once, reused across Monte Carlo runs)."""

    batch: ObservationBatch  # noise-free values
    sat_pos: F64  # (n_sat, n_t, 3) truth ECEF
    sat_vel: F64
    receiver: ReceiverTruth
    sat_freq_offset: F64  # (n_sat,) fractional transmit-frequency offsets used


def build_geometry(
    groups: Sequence[SignalGroup],
    grid: UtcGrid,
    receiver: ReceiverTruth,
    sat_freq_offset: Sequence[float] | F64 | None = None,
    sat_clock_bias_s: F64 | None = None,
) -> SimGeometry:
    """Compute noise-free observables for all visible satellites on ``grid``."""
    pos_l, vel_l, ids, cons, carriers, gidx = [], [], [], [], [], []
    for g_i, g in enumerate(groups):
        p, v = g.ephemeris.itrs(grid)
        pos_l.append(p)
        vel_l.append(v)
        ids += list(g.ephemeris.sat_ids)
        cons += [g.name] * len(g.ephemeris.sat_ids)
        carriers += [g.carrier_hz] * len(g.ephemeris.sat_ids)
        gidx += [g_i] * len(g.ephemeris.sat_ids)
    sat_pos = np.concatenate(pos_l)
    sat_vel = np.concatenate(vel_l)
    n_sat = sat_pos.shape[0]
    df = np.zeros(n_sat) if sat_freq_offset is None else np.asarray(sat_freq_offset, dtype=np.float64)
    fes = tuple(sorted({g.frontend for g in groups}))

    rr = range_rate(sat_pos, sat_vel, receiver.pos_m[None], receiver.vel_mps[None])
    lat, lon, h = ecef_to_geodetic(receiver.pos_m[0])
    site = GeodeticPosition(float(lat), float(lon), float(h))
    el = look_angles(sat_pos, sat_vel, site).elevation_rad  # static-site elevation (fine for ground users)
    if float(np.max(np.ptp(receiver.pos_m, axis=0))) > 1.0:  # moving receiver: per-epoch elevation
        up = receiver.pos_m / np.linalg.norm(receiver.pos_m, axis=1, keepdims=True)
        el = np.arcsin(np.clip(np.sum(rr.los * up[None], axis=-1), -1, 1))

    rows: dict[str, list[F64 | I64]] = {k: [] for k in ("t", "sat", "kind", "val", "sig", "car", "fe", "el")}
    for s in range(n_sat):
        g = groups[gidx[s]]
        vis = np.isfinite(el[s]) & (el[s] >= g.min_elevation_rad)
        if not vis.any():
            continue
        ti = np.flatnonzero(vis)
        lo = receiver.frontend_lo_offset.get(g.frontend, 0.0)
        prr = rr.rho_dot_mps[s, ti] + C * (receiver.clock_drift[ti] + lo - df[s])
        for kind in g.kinds:
            if kind is ObsKind.DOPPLER:
                val = doppler_hz(prr, g.carrier_hz)
            elif kind is ObsKind.PSEUDORANGE_RATE:
                val = prr
            elif kind is ObsKind.DOPPLER_RATE:
                val = doppler_rate_hz_s(rr.rho_ddot_mps2[s, ti], g.carrier_hz)
            elif kind is ObsKind.PSEUDORANGE:
                dts = 0.0 if sat_clock_bias_s is None else sat_clock_bias_s[s, ti]
                val = rr.rho_m[s, ti] + C * (receiver.clock_bias_s[ti] - dts)
            else:
                raise NotImplementedError(kind)
            rows["t"].append(ti)
            rows["sat"].append(np.full(ti.size, s))
            rows["kind"].append(np.full(ti.size, KIND_INDEX[kind]))
            rows["val"].append(np.asarray(val, dtype=np.float64))
            rows["sig"].append(np.full(ti.size, g.sigmas[kind]))
            rows["car"].append(np.full(ti.size, g.carrier_hz))
            rows["fe"].append(np.full(ti.size, fes.index(g.frontend)))
            rows["el"].append(el[s, ti])
    if not rows["t"]:
        raise ValueError("no visible satellites in scenario")
    t_idx = np.concatenate(rows["t"]).astype(np.int64)
    order = np.lexsort((np.concatenate(rows["sat"]), t_idx))
    cat = {k: np.asarray(np.concatenate(v)[order], dtype=np.float64) for k, v in rows.items()}
    epochs = grid.offsets_s()
    batch = ObservationBatch(
        grid.start,
        epochs[cat["t"].astype(np.int64)],
        cat["t"].astype(np.int64),
        epochs,
        cat["sat"].astype(np.int64),
        cat["kind"].astype(np.int64),
        cat["val"],
        cat["sig"],
        cat["car"],
        cat["fe"].astype(np.int64),
        tuple(ids),
        tuple(cons),
        fes,
        None,
        cat["el"],
    )
    return SimGeometry(batch, sat_pos, sat_vel, receiver, df)


def add_noise(geom: SimGeometry, rng: np.random.Generator) -> ObservationBatch:
    """White Gaussian noise with each row's sigma."""
    b = geom.batch
    return b.with_values(b.value + rng.normal(size=len(b)) * b.sigma)
