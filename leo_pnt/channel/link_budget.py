"""Downlink C/N0 with simulated antenna patterns (brief Sections 15.3 and 8).

C/N0 [dB-Hz] = EIRP - FSPL(range, f) + G_rx(el, az, tx polarization) - L_misc - 10 log10(k T_sys)

``G_rx`` comes from an :class:`~leo_pnt.antennas.patterns.AntennaPattern` (realised gain, so
mismatch is included). ``T_sys = T_ant + T_rx`` with ``T_rx = 290 (F - 1)``; ``T_ant`` is a
configured sky/environment temperature (at VHF the galactic background dominates; see
``configs/link/*.yaml`` for values and sources). The satellite EIRP is usually not published:
configs mark it as an assumption, so absolute C/N0 values are only indicative, while
**differences between antennas** (the Week 3 comparison) do not depend on it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from leo_pnt.antennas.patterns import AntennaPattern
from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_enu, enu_to_az_el_range, geodetic_to_ecef
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import GeodeticPosition
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import TleRecord

F64 = NDArray[np.float64]
BOLTZMANN_DB = -228.5991672  # 10 log10(1.380649e-23)


@dataclass(frozen=True)
class LinkParams:
    name: str
    carrier_hz: float
    eirp_dbw: float
    tx_polarization: str = "RHCP"
    t_ant_k: float = 300.0
    rx_noise_figure_db: float = 2.0
    misc_loss_db: float = 1.0  # cable, atmosphere, pointing (configured)
    meta: dict[str, Any] | None = None

    @property
    def t_sys_k(self) -> float:
        return self.t_ant_k + 290.0 * (10 ** (self.rx_noise_figure_db / 10) - 1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> LinkParams:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        keys = {
            "name",
            "carrier_hz",
            "eirp_dbw",
            "tx_polarization",
            "t_ant_k",
            "rx_noise_figure_db",
            "misc_loss_db",
        }
        return cls(**{k: d[k] for k in keys if k in d}, meta={k: v for k, v in d.items() if k not in keys})


def fspl_db(range_m: F64 | float, freq_hz: float) -> F64:
    out: F64 = 20 * np.log10(4 * math.pi * np.asarray(range_m, dtype=np.float64) * freq_hz / C)
    return out


def galactic_sky_temp_k(freq_hz: float) -> float:
    """Median galactic noise temperature, T ~ 60 * lambda^2.55 K (lambda in m); common
    approximation of the ITU-R P.372 galactic-noise curve, valid roughly 30 MHz - 1 GHz."""
    return float(60.0 * (C / freq_hz) ** 2.55)


def cn0_dbhz(range_m: F64, el_deg: F64, az_deg: F64, pattern: AntennaPattern, link: LinkParams) -> F64:
    g = pattern.gain_dbi(el_deg, az_deg, link.tx_polarization)
    out: F64 = (
        link.eirp_dbw
        - fspl_db(range_m, link.carrier_hz)
        + g
        - link.misc_loss_db
        - (BOLTZMANN_DB + 10 * math.log10(link.t_sys_k))
    )
    return out


@dataclass
class PassGeometry:
    sat_ids: tuple[str, ...]
    t_s: F64  # seconds from start
    el_deg: F64  # (n_sat, n_t)
    az_deg: F64
    range_m: F64


def pass_geometry(
    records: Sequence[TleRecord],
    site: GeodeticPosition,
    start: TimeTag,
    duration_s: float,
    step_s: float = 10.0,
) -> PassGeometry:
    grid = UtcGrid.build(start, duration_s, step_s)
    prop = propagate_itrs(records, grid)
    r0 = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    enu = ecef_to_enu(prop.pos_m, r0, site.lat_rad, site.lon_rad)
    az, el, rng = enu_to_az_el_range(enu)
    return PassGeometry(prop.sat_ids, grid.t_s, np.degrees(el), np.degrees(az), rng)


def compare_antennas(
    geom: PassGeometry,
    patterns: dict[str, AntennaPattern],
    link: LinkParams,
    min_el_deg: float = 0.0,
    thresholds_dbhz: Sequence[float] = (40.0, 45.0, 50.0),
) -> dict[str, dict[str, float]]:
    """Pass-integrated comparison: for every visible (sat, epoch) sample above ``min_el_deg``,
    mean C/N0 and the fraction of visible time above each tracking threshold."""
    vis = geom.el_deg > min_el_deg
    out: dict[str, dict[str, float]] = {}
    for name, pat in patterns.items():
        c = cn0_dbhz(geom.range_m[vis], geom.el_deg[vis], geom.az_deg[vis], pat, link)
        row = {
            "mean_cn0_dbhz": float(np.mean(c)),
            "median_cn0_dbhz": float(np.median(c)),
            "p10_cn0_dbhz": float(np.percentile(c, 10)),
            "visible_samples": int(c.size),
        }
        for th in thresholds_dbhz:
            row[f"frac_above_{th:g}_dbhz"] = float(np.mean(c >= th))
        out[name] = row
    return out
