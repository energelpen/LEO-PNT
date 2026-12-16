"""Vectorised SGP4 propagation over satellites x times (via ``sgp4.api.SatrecArray``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.frames import teme_to_itrs
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import EphemerisSource, Frame, SatState
from leo_pnt.orbits.tle import TleRecord

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class PropagationResult:
    """Positions [m] / velocities [m/s] with shape (n_sat, n_time, 3) in ``frame``.

    ``error`` holds SGP4 error codes (0 = ok) with shape (n_sat, n_time); rows with a
    non-zero code are NaN.
    """

    frame: Frame
    grid: UtcGrid
    sat_ids: tuple[str, ...]
    norad_ids: tuple[int, ...]
    pos_m: F64
    vel_mps: F64
    error: NDArray[np.int_]


def _ut1_split(grid: UtcGrid) -> tuple[F64, F64]:
    t = grid.to_skyfield()
    return (
        np.asarray(t.whole, dtype=np.float64) * np.ones(len(grid)),
        np.asarray(t.ut1_fraction, dtype=np.float64) * np.ones(len(grid)),
    )


def propagate_teme(records: Sequence[TleRecord], grid: UtcGrid) -> PropagationResult:
    from sgp4.api import SatrecArray

    sats = SatrecArray([r.satrec() for r in records])
    err, r_km, v_kmps = sats.sgp4(grid.jd, grid.fr)
    pos = np.asarray(r_km, dtype=np.float64) * 1e3
    vel = np.asarray(v_kmps, dtype=np.float64) * 1e3
    e = np.asarray(err, dtype=np.int_)
    pos[e != 0] = np.nan
    vel[e != 0] = np.nan
    return PropagationResult(
        Frame.TEME,
        grid,
        tuple(r.name for r in records),
        tuple(r.norad_id for r in records),
        pos,
        vel,
        e,
    )


def propagate_itrs(records: Sequence[TleRecord], grid: UtcGrid) -> PropagationResult:
    teme = propagate_teme(records, grid)
    jd_ut1, fr_ut1 = _ut1_split(grid)
    pos, vel = teme_to_itrs(teme.pos_m, teme.vel_mps, jd_ut1[None, :], fr_ut1[None, :])
    return PropagationResult(Frame.ITRS, grid, teme.sat_ids, teme.norad_ids, pos, vel, teme.error)


def sat_state(record: TleRecord, t: TimeTag, frame: Frame = Frame.ITRS) -> SatState:
    """Single-epoch :class:`SatState` (TEME or ITRS) from a TLE."""
    if frame not in (Frame.TEME, Frame.ITRS):
        raise ValueError("sat_state supports TEME and ITRS")
    grid = UtcGrid.build(t, 0.0, 1.0)
    res = propagate_itrs([record], grid) if frame is Frame.ITRS else propagate_teme([record], grid)
    if res.error[0, 0] != 0:
        raise RuntimeError(f"SGP4 error code {res.error[0, 0]} for {record.name}")
    meta: dict[str, Any] = {
        "norad_id": record.norad_id,
        "tle_epoch": record.epoch.iso(),
        "tle_age_days": record.age_days(t),
    }
    return SatState(
        record.name,
        grid.start,
        frame,
        res.pos_m[0, 0],
        res.vel_mps[0, 0],
        EphemerisSource.TLE_SGP4,
        meta=meta,
    )
