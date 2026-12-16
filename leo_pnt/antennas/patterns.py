"""Antenna pattern tables (brief Section 15.3) used by the link budget.

A pattern holds RHCP and LHCP realised gain [dBi] on an (elevation, azimuth) grid at one
frequency. Elevation is above the local horizon (90 deg = zenith), azimuth is clockwise from
north (antenna x-axis = east, y-axis = north). ``gain_dbi(el, az, pol)`` picks the gain for the
transmitter's polarization: RHCP/LHCP use the matching component; LINEAR uses the mean of the two
CP gains (a linearly polarised wave splits equally into RHCP and LHCP).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator

F64 = NDArray[np.float64]
FLOOR_DBI = -40.0


@dataclass
class AntennaPattern:
    name: str
    freq_hz: float
    el_deg: F64  # ascending, within [-90, 90]
    az_deg: F64  # ascending, [0, 360]
    g_rhcp_dbi: F64  # (n_el, n_az)
    g_lhcp_dbi: F64
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shp = (self.el_deg.size, self.az_deg.size)
        if self.g_rhcp_dbi.shape != shp or self.g_lhcp_dbi.shape != shp:
            raise ValueError("gain arrays must be (n_el, n_az)")
        self._interp: dict[str, RegularGridInterpolator] = {}

    @property
    def g_total_dbi(self) -> F64:
        out: F64 = 10 * np.log10(10 ** (self.g_rhcp_dbi / 10) + 10 ** (self.g_lhcp_dbi / 10))
        return out

    def axial_ratio_db(self) -> F64:
        """Axial ratio from the CP gain ratio: AR = (|ER|+|EL|)/(|ER|-|EL|)."""
        er = 10 ** (self.g_rhcp_dbi / 20)
        el = 10 ** (self.g_lhcp_dbi / 20)
        ar = (er + el) / np.maximum(np.abs(er - el), 1e-12)
        out: F64 = 20 * np.log10(np.minimum(ar, 1e6))
        return out

    def _table(self, pol: str) -> F64:
        p = pol.upper()
        if p == "RHCP":
            return self.g_rhcp_dbi
        if p == "LHCP":
            return self.g_lhcp_dbi
        if p == "LINEAR":
            lin: F64 = 10 * np.log10(0.5 * (10 ** (self.g_rhcp_dbi / 10) + 10 ** (self.g_lhcp_dbi / 10)))
            return lin
        if p == "TOTAL":
            return self.g_total_dbi
        raise ValueError(f"unknown polarization {pol!r}")

    def gain_dbi(self, el_deg: ArrayLike, az_deg: ArrayLike, pol: str = "RHCP") -> F64:
        p = pol.upper()
        if p not in self._interp:
            self._interp[p] = RegularGridInterpolator(
                (self.el_deg, self.az_deg), self._table(p), bounds_error=False, fill_value=None
            )
        e = np.clip(np.asarray(el_deg, dtype=np.float64), self.el_deg[0], self.el_deg[-1])
        a = np.mod(np.asarray(az_deg, dtype=np.float64), 360.0)
        e, a = np.broadcast_arrays(e, a)
        out: F64 = self._interp[p](np.stack([e.ravel(), a.ravel()], axis=-1)).reshape(e.shape)
        return out

    def azimuth_mean(self, pol: str = "RHCP") -> F64:
        """Gain averaged (in power) over azimuth, per elevation [dBi]."""
        out: F64 = 10 * np.log10(np.mean(10 ** (self._table(pol)[:, :-1] / 10), axis=1))
        return out

    # ---- I/O -------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p.with_suffix(".npz"),
            el_deg=self.el_deg,
            az_deg=self.az_deg,
            g_rhcp_dbi=self.g_rhcp_dbi,
            g_lhcp_dbi=self.g_lhcp_dbi,
        )
        p.with_suffix(".json").write_text(
            json.dumps({"name": self.name, "freq_hz": self.freq_hz, "meta": self.meta}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> AntennaPattern:
        p = Path(path)
        d = np.load(p.with_suffix(".npz"))
        info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(
            info["name"],
            float(info["freq_hz"]),
            d["el_deg"],
            d["az_deg"],
            d["g_rhcp_dbi"],
            d["g_lhcp_dbi"],
            info["meta"],
        )

    def to_csv(self, path: str | Path) -> None:
        """Long-format table: el_deg, az_deg, g_rhcp_dbi, g_lhcp_dbi, ar_db."""
        ee, aa = np.meshgrid(self.el_deg, self.az_deg, indexing="ij")
        ar = self.axial_ratio_db()
        rows = np.column_stack(
            [ee.ravel(), aa.ravel(), self.g_rhcp_dbi.ravel(), self.g_lhcp_dbi.ravel(), ar.ravel()]
        )
        np.savetxt(
            path,
            rows,
            delimiter=",",
            fmt="%.3f",
            header="el_deg,az_deg,g_rhcp_dbi,g_lhcp_dbi,ar_db",
            comments="",
        )


def isotropic(freq_hz: float, pol: str = "RHCP") -> AntennaPattern:
    """0 dBi in ``pol`` (the other CP component at the floor); the textbook assumption."""
    el = np.linspace(-90.0, 90.0, 37)
    az = np.linspace(0.0, 360.0, 37)
    main = np.zeros((el.size, az.size))
    other = np.full_like(main, FLOOR_DBI)
    r, lft = (main, other) if pol.upper() == "RHCP" else (other, main)
    return AntennaPattern(f"isotropic-{pol.lower()}", freq_hz, el, az, r, lft, {"source": "assumption"})


def cp_from_fields(
    e_theta: NDArray[np.complexfloating], e_phi: NDArray[np.complexfloating]
) -> tuple[F64, F64]:
    """Fractions of radiated power in RHCP and LHCP (IEEE, e^{+j w t} convention, outward wave).

    RHCP unit vector (theta_hat - j phi_hat)/sqrt(2), so E_R = (E_theta + j E_phi)/sqrt(2)."""
    er = np.abs(e_theta + 1j * e_phi) ** 2 / 2
    el = np.abs(e_theta - 1j * e_phi) ** 2 / 2
    tot = np.maximum(er + el, 1e-300)
    return np.asarray(er / tot, dtype=np.float64), np.asarray(el / tot, dtype=np.float64)
