"""Receiver-satellite geometry: look angles, range rate, visibility and pass prediction.

Pass prediction: coarse vectorised SGP4 scan over all satellites, then per-pass refinement
of AOS/LOS (bisection on elevation - mask) and TCA (golden-section on elevation).
Only passes that are complete (rise and set) inside the requested window are reported.
A pass whose peak lies above the mask for less than one coarse step can be missed; use a
smaller ``coarse_step_s`` for low masks / short passes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import SECONDS_PER_DAY
from leo_pnt.core.frames import (
    ecef_to_enu,
    enu_to_az_el_range,
    geodetic_to_ecef,
    teme_to_itrs,
)
from leo_pnt.core.time import TimeScale, TimeTag, UtcGrid
from leo_pnt.core.types import GeodeticPosition, PassInfo
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import TleRecord

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class LookAngles:
    """Topocentric quantities, arrays broadcast over (sat, time)."""

    azimuth_rad: F64
    elevation_rad: F64
    range_m: F64
    range_rate_mps: F64  # positive = receding


def look_angles(sat_pos_ecef_m: F64, sat_vel_ecef_mps: F64, site: GeodeticPosition) -> LookAngles:
    """Look angles and geometric range rate of ECEF satellite states from a static site."""
    site_ecef = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    enu = ecef_to_enu(sat_pos_ecef_m, site_ecef, site.lat_rad, site.lon_rad)
    az, el, rng = enu_to_az_el_range(enu)
    los = (sat_pos_ecef_m - site_ecef) / rng[..., None]
    rr = np.sum(los * sat_vel_ecef_mps, axis=-1)
    return LookAngles(az, el, rng, rr)


class _SingleSat:
    """Fast SGP4 + TEME->ITRS evaluation of one satellite at offsets from a UTC epoch."""

    def __init__(self, record: TleRecord, start: TimeTag, dut1_s: float) -> None:
        from sgp4.api import SatrecArray

        self._sats = SatrecArray([record.satrec()])
        self._jd0, self._fr0 = start.to_scale(TimeScale.UTC).jd_split()
        self._dut1_d = dut1_s / SECONDS_PER_DAY

    def state(self, offsets_s: F64) -> tuple[F64, F64]:
        fr = self._fr0 + np.asarray(offsets_s, dtype=np.float64) / SECONDS_PER_DAY
        jd = np.full_like(fr, self._jd0)
        _, r, v = self._sats.sgp4(jd, fr)
        r_e, v_e = teme_to_itrs(
            np.asarray(r[0], dtype=np.float64) * 1e3,
            np.asarray(v[0], dtype=np.float64) * 1e3,
            jd,
            fr + self._dut1_d,
        )
        return r_e, v_e


def _dut1_seconds(t: TimeTag) -> float:
    sky = t.to_skyfield()
    return float(sky.dut1)


def predict_passes(
    records: Sequence[TleRecord],
    site: GeodeticPosition,
    start: TimeTag,
    duration_s: float,
    min_elevation_rad: float = math.radians(10.0),
    coarse_step_s: float = 20.0,
    constellation: str = "",
    time_tol_s: float = 0.05,
) -> list[PassInfo]:
    """Predict complete passes above ``min_elevation_rad`` for all ``records``."""
    grid = UtcGrid.build(start, duration_s, coarse_step_s)
    prop = propagate_itrs(records, grid)
    la = look_angles(prop.pos_m, prop.vel_mps, site)
    el = np.where(np.isfinite(la.elevation_rad), la.elevation_rad, -np.pi / 2)
    above = el >= min_elevation_rad
    dut1 = _dut1_seconds(grid.start)
    offs: list[float] = grid.offsets_s().tolist()
    passes: list[PassInfo] = []

    for i, rec in enumerate(records):
        a = above[i]
        if not a.any():
            continue
        rises: list[int] = np.flatnonzero(~a[:-1] & a[1:]).tolist()  # crossing k..k+1
        sets: list[int] = np.flatnonzero(a[:-1] & ~a[1:]).tolist()
        if not rises:
            continue
        ev = _SingleSat(rec, grid.start, dut1)

        def elev(t_s: float, ev: _SingleSat = ev) -> float:
            r, _ = ev.state(np.array([t_s]))
            return float(look_angles(r, np.zeros_like(r), site).elevation_rad[0])

        for k in rises:
            later_sets = [j for j in sets if j > k]
            if not later_sets:
                continue  # pass not complete inside the window
            m = later_sets[0]
            t_aos = _bisect(lambda t: elev(t) - min_elevation_rad, offs[k], offs[k + 1], time_tol_s)
            t_los = _bisect(lambda t: min_elevation_rad - elev(t), offs[m], offs[m + 1], time_tol_s)
            kmax = k + 1 + int(np.argmax(el[i, k + 1 : m + 1]))
            lo = max(offs[kmax - 1], t_aos)
            hi = min(offs[min(kmax + 1, len(offs) - 1)], t_los)
            t_tca = _golden_max(elev, lo, hi, time_tol_s)

            ts = np.linspace(t_aos, t_los, 121)
            r, v = ev.state(ts)
            lk = look_angles(r, v, site)
            r_tca, _ = ev.state(np.array([t_tca]))
            el_tca = float(look_angles(r_tca, np.zeros_like(r_tca), site).elevation_rad[0])
            tca_tag = grid.start.add_seconds(t_tca)
            passes.append(
                PassInfo(
                    sat_id=rec.name,
                    norad_id=rec.norad_id,
                    constellation=constellation,
                    aos=grid.start.add_seconds(t_aos),
                    tca=tca_tag,
                    los=grid.start.add_seconds(t_los),
                    max_elevation_rad=el_tca,
                    aos_azimuth_rad=float(lk.azimuth_rad[0]),
                    los_azimuth_rad=float(lk.azimuth_rad[-1]),
                    min_elevation_rad=min_elevation_rad,
                    max_abs_range_rate_mps=float(np.max(np.abs(lk.range_rate_mps))),
                    tle_age_days=rec.age_days(tca_tag),
                )
            )
    passes.sort(key=lambda p: p.aos.seconds_since(grid.start))
    return passes


def _bisect(fn: Callable[[float], float], lo: float, hi: float, tol: float) -> float:
    """Sign-change root of ``fn`` on [lo, hi] (f(lo) < 0 <= f(hi))."""
    flo = fn(lo)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        fm = fn(mid)
        if (fm >= 0) == (flo >= 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _golden_max(fn: Callable[[float], float], lo: float, hi: float, tol: float) -> float:
    """Maximiser of unimodal ``fn`` on [lo, hi] (golden-section search)."""
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = fn(c), fn(d)
    while hi - lo > tol:
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = fn(d)
    return 0.5 * (lo + hi)
