"""Satellite association of unlabelled Doppler tracks (brief Section 8, step 5).

Each measured track (received frequency vs time from one tracked channel) is compared with the
TLE-predicted Doppler of every candidate satellite, at an approximate receiver position:

    f_rx(t) - f_ref * (1 - rho_dot_pred(t) / c) = a + b (t - t_mid) + noise

``a`` absorbs the unknown transmit-frequency offset of the channel and ``b`` the receiver
oscillator drift and TLE along-track error; both are solved by weighted linear least squares.
The cost of a pair is the RMS of what is left [Hz] (infinite if the satellite is below the
horizon for most of the track). Tracks and satellites are matched with the Hungarian algorithm
(``scipy.optimize.linear_sum_assignment``) under a gate. The margin (second-best cost / best
cost for each track) measures how clear each assignment is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from leo_pnt.channel.doppler import range_rate
from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_enu, enu_to_az_el_range, geodetic_to_ecef
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import Observation, ObsKind
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import TleRecord

F64 = NDArray[np.float64]
BIG = 1e12


@dataclass(frozen=True)
class Track:
    track_id: str
    t: tuple[TimeTag, ...]
    f_rx_hz: F64
    sigma_hz: F64
    f_ref_hz: float

    @classmethod
    def from_observations(cls, obs: Sequence[Observation]) -> list[Track]:
        by: dict[str, list[Observation]] = {}
        for o in obs:
            if o.kind is ObsKind.DOPPLER:
                by.setdefault(o.sat_id, []).append(o)
        out = []
        for tid, rows in sorted(by.items()):
            ref = rows[0].t_rx
            rows.sort(key=lambda o: o.t_rx.seconds_since(ref))
            out.append(
                cls(
                    tid,
                    tuple(o.t_rx for o in rows),
                    np.array([o.carrier_hz + o.value for o in rows]),
                    np.array([o.sigma for o in rows]),
                    float(rows[0].carrier_hz),
                )
            )
        return out


@dataclass(frozen=True)
class Assignment:
    track_id: str
    sat_id: str | None
    cost_hz: float
    offset_hz: float
    drift_hz_s: float
    margin: float  # second-best cost / best cost for this track (inf if only one candidate)
    n: int


def _fit_cost(t: F64, resid: F64, sigma: F64) -> tuple[float, float, float]:
    tm = t - np.mean(t)
    a = np.column_stack([np.ones_like(tm), tm]) / sigma[:, None]
    coef, *_ = np.linalg.lstsq(a, resid / sigma, rcond=None)
    r = resid - (coef[0] + coef[1] * tm)
    return float(np.sqrt(np.mean(r**2))), float(coef[0]), float(coef[1])


def predicted_doppler(
    records: Sequence[TleRecord], times: Sequence[TimeTag], r_rx_ecef: F64, f_ref_hz: float
) -> tuple[F64, F64]:
    """(Doppler [Hz], elevation [deg]) per (satellite, time) at ``r_rx_ecef`` for carrier ``f_ref``."""
    t0 = times[0]
    offs = np.array([t.seconds_since(t0) for t in times])
    grid = UtcGrid.from_offsets(t0, offs)
    prop = propagate_itrs(records, grid)
    rr = range_rate(prop.pos_m, prop.vel_mps, np.broadcast_to(r_rx_ecef, prop.pos_m.shape))
    from leo_pnt.core.frames import ecef_to_geodetic

    lat, lon, _ = ecef_to_geodetic(r_rx_ecef)
    _, el, _ = enu_to_az_el_range(ecef_to_enu(prop.pos_m, r_rx_ecef, float(lat), float(lon)))
    return -f_ref_hz * rr.rho_dot_mps / C, np.degrees(el)


def cost_matrix(
    tracks: Sequence[Track], records: Sequence[TleRecord], r_rx_ecef: F64, min_visible: float = 0.8
) -> tuple[F64, F64, F64]:
    """(cost [Hz], offset [Hz], drift [Hz/s]) arrays of shape (n_tracks, n_sats)."""
    cost = np.full((len(tracks), len(records)), BIG)
    off = np.zeros_like(cost)
    drift = np.zeros_like(cost)
    for i, tr in enumerate(tracks):
        dop, el = predicted_doppler(records, tr.t, r_rx_ecef, tr.f_ref_hz)
        t = np.array([x.seconds_since(tr.t[0]) for x in tr.t])
        meas = tr.f_rx_hz - tr.f_ref_hz
        for j in range(len(records)):
            if not np.all(np.isfinite(dop[j])) or np.mean(el[j] > 0.0) < min_visible:
                continue
            cost[i, j], off[i, j], drift[i, j] = _fit_cost(t, meas - dop[j], tr.sigma_hz)
    return cost, off, drift


def associate(
    tracks: Sequence[Track],
    records: Sequence[TleRecord],
    r_rx_ecef: F64,
    gate_hz: float = 50.0,
) -> list[Assignment]:
    cost, off, drift = cost_matrix(tracks, records, r_rx_ecef)
    rows, cols = linear_sum_assignment(cost)
    out: list[Assignment] = []
    assigned = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    for i, tr in enumerate(tracks):
        j = assigned.get(i)
        srt = np.sort(cost[i])
        margin = float(srt[1] / srt[0]) if srt.size > 1 and srt[0] > 0 and srt[1] < BIG else math.inf
        if j is None or cost[i, j] > gate_hz:
            out.append(
                Assignment(
                    tr.track_id,
                    None,
                    float(srt[0]) if srt.size else math.inf,
                    0.0,
                    0.0,
                    margin,
                    tr.f_rx_hz.size,
                )
            )
            continue
        out.append(
            Assignment(
                tr.track_id,
                records[j].name,
                float(cost[i, j]),
                float(off[i, j]),
                float(drift[i, j]),
                margin,
                tr.f_rx_hz.size,
            )
        )
    return out


def relabel(
    obs: Sequence[Observation], assignments: Sequence[Assignment], drop_unassigned: bool = True
) -> list[Observation]:
    """Replace ``UNASSOCIATED:*`` IDs with the assigned satellite names (meta keeps the track id)."""
    amap = {a.track_id: a for a in assignments}
    out = []
    for o in obs:
        a = amap.get(o.sat_id)
        if a is None or a.sat_id is None:
            if not drop_unassigned:
                out.append(o)
            continue
        meta = {**o.meta, "track_id": o.sat_id, "assoc_cost_hz": a.cost_hz, "assoc_margin": a.margin}
        out.append(replace(o, sat_id=a.sat_id, meta=meta))
    return out


def approx_ecef(lat_deg: float, lon_deg: float, h_m: float) -> F64:
    return geodetic_to_ecef(math.radians(lat_deg), math.radians(lon_deg), h_m)
