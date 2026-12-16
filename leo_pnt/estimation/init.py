"""Initial position from Doppler passes, with the mirror ambiguity kept explicit (brief Sec 8).

Two complementary methods:

* :func:`tca_hypotheses` (single pass, no prior): the time of closest approach (TCA) is where
  the Doppler *rate* is extreme (this is insensitive to the unknown transmit-frequency offset,
  unlike the Doppler zero crossing). At TCA the receiver lies in the plane through the satellite
  perpendicular to its ECEF velocity, at the minimum range ``rho_min = v^2 / |rho_ddot|``. Intersecting
  that circle with the ellipsoid at an assumed height gives **two** points, one on each side of
  the ground track: the mirror ambiguity.
* :func:`grid_search` (any number of passes): Doppler residual cost over a lat/lon grid, with the
  per-track offset and drift removed by linear least squares at every node. Local minima are
  the hypotheses.

:func:`resolve` runs the static batch solver from every hypothesis and declares the ambiguity
resolved only if the best chi-square beats every other by ``delta_chi2`` (a second satellite,
a height constraint or a later pass do this); otherwise all hypotheses are kept.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_geodetic, geodetic_to_ecef
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import Observation, ObsKind
from leo_pnt.estimation.batch_ls import BatchLSResult, StaticOptions, solve_static
from leo_pnt.estimation.models import gather
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import TleRecord
from leo_pnt.sim.measurement_sim import ObservationBatch

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Hypothesis:
    pos_ecef: F64
    source: str
    cost: float = math.nan

    @property
    def lat_lon_h(self) -> tuple[float, float, float]:
        lat, lon, h = ecef_to_geodetic(self.pos_ecef)
        return math.degrees(float(lat)), math.degrees(float(lon)), float(h)


# ---- single pass: TCA + Doppler-rate geometry --------------------------------------------------
def tca_from_rate(t_s: F64, rate_hz_s: F64) -> tuple[float, float]:
    """(TCA [s], Doppler rate at TCA [Hz/s]) from a parabola through the rate extremum."""
    k = int(np.argmax(np.abs(rate_hz_s)))
    lo, hi = max(0, k - 15), min(t_s.size, k + 16)
    if hi - lo < 5:
        raise ValueError("Doppler-rate extremum too close to the track edge (TCA not observed)")
    c = np.polyfit(t_s[lo:hi] - t_s[k], rate_hz_s[lo:hi], 2)
    if c[0] == 0 or not (lo < k < hi - 1):
        return float(t_s[k]), float(rate_hz_s[k])
    dt = -c[1] / (2 * c[0])
    if abs(dt) > (t_s[hi - 1] - t_s[lo]) / 2:
        return float(t_s[k]), float(rate_hz_s[k])
    return float(t_s[k] + dt), float(np.polyval(c, dt))


def tca_hypotheses(
    obs: Sequence[Observation], record: TleRecord, height_m: float = 0.0, n_scan: int = 3600
) -> list[Hypothesis]:
    """Both mirror positions from one satellite pass (needs DOPPLER_RATE observations through TCA)."""
    ref = obs[0].t_rx
    rows = sorted((o for o in obs if o.kind is ObsKind.DOPPLER_RATE), key=lambda o: o.t_rx.seconds_since(ref))
    if len(rows) < 10:
        raise ValueError("need Doppler-rate observations")
    t0 = rows[0].t_rx
    t = np.array([o.t_rx.seconds_since(t0) for o in rows])
    tca, rate = tca_from_rate(t, np.array([o.value for o in rows]))
    f_c = rows[0].carrier_hz
    rho_ddot = -rate * C / f_c  # rate = -(f/c) rho_ddot
    tt = t0.add_seconds(tca)
    prop = propagate_itrs([record], UtcGrid.build(tt, 0.0, 1.0))
    r_s, v_s = prop.pos_m[0, 0], prop.vel_mps[0, 0]
    v2 = float(v_s @ v_s)
    if rho_ddot <= 0:
        raise ValueError("Doppler rate at TCA has the wrong sign for a pass")
    rho = v2 / rho_ddot
    n1 = np.cross(v_s, r_s)
    n1 /= np.linalg.norm(n1)  # cross-track
    n2 = np.cross(n1, v_s)
    n2 /= np.linalg.norm(n2)  # radial-ish, perpendicular to v
    if n2 @ r_s > 0:
        n2 = -n2  # pointing down
    a = np.linspace(-math.pi, math.pi, n_scan, endpoint=False)
    pts = r_s[None, :] + rho * (np.cos(a)[:, None] * n2[None, :] + np.sin(a)[:, None] * n1[None, :])
    _, _, h = ecef_to_geodetic(pts)
    g = h - height_m
    out: list[Hypothesis] = []
    for i in range(n_scan):
        j = (i + 1) % n_scan
        if g[i] == 0 or g[i] * g[j] < 0:
            # keep the near-side roots only (the far side is the other end of the chord)
            ai = a[i] - g[i] * (a[j] - a[i]) / (g[j] - g[i]) if g[j] != g[i] else a[i]
            if abs(ai) > math.pi / 2:
                continue
            p = r_s + rho * (math.cos(ai) * n2 + math.sin(ai) * n1)
            side = "left" if math.sin(ai) > 0 else "right"
            out.append(Hypothesis(p, f"tca:{record.name}:{side}"))
    return out


# ---- grid search -------------------------------------------------------------------------------
@dataclass
class GridResult:
    lat_deg: F64
    lon_deg: F64
    cost: F64  # (n_lat, n_lon) sum of squared normalised residuals after offset/drift removal
    minima: list[Hypothesis] = field(default_factory=list)


def _doppler_rows(batch: ObservationBatch) -> NDArray[np.bool_]:
    from leo_pnt.estimation.models import K_DOP

    out: NDArray[np.bool_] = batch.kind == K_DOP
    return out


def grid_search(
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    center_lat_deg: float,
    center_lon_deg: float,
    half_width_deg: float = 10.0,
    step_deg: float = 0.25,
    height_m: float = 0.0,
    n_minima: int = 4,
) -> GridResult:
    """Cost of every node; per satellite a constant + linear term is removed (unknown offsets)."""
    from leo_pnt.channel.doppler import range_rate

    rows = _doppler_rows(batch)
    sp, sv = sat_pos[rows], sat_vel[rows]
    z = batch.value[rows]
    w = 1.0 / batch.sigma[rows]
    f_c = batch.carrier_hz[rows] / C
    sats = batch.sat[rows]
    t = batch.t_s[rows]
    lats = np.arange(center_lat_deg - half_width_deg, center_lat_deg + half_width_deg + 1e-9, step_deg)
    lons = np.arange(center_lon_deg - half_width_deg, center_lon_deg + half_width_deg + 1e-9, step_deg)
    lats = lats[np.abs(lats) <= 89.0]
    cost = np.full((lats.size, lons.size), np.inf)
    groups = [np.flatnonzero(sats == s) for s in np.unique(sats)]
    for i, la in enumerate(lats):
        r = geodetic_to_ecef(np.radians(la), np.radians(lons), np.full(lons.size, height_m))  # (n_lon, 3)
        rr = range_rate(sp[None, :, :], sv[None, :, :], r[:, None, :], light_time=False)
        res = z[None, :] + f_c[None, :] * rr.rho_dot_mps  # z - h, h = -f/c rho_dot
        tot = np.zeros(lons.size)
        for g in groups:
            tg = t[g] - t[g].mean()
            a = np.column_stack([np.ones(g.size), tg]) * w[g][:, None]
            q, _ = np.linalg.qr(a)
            rw = res[:, g] * w[g][None, :]
            proj = (rw @ q) @ q.T
            tot += np.sum((rw - proj) ** 2, axis=1)
        cost[i] = tot
    gr = GridResult(lats, lons, cost)
    # local minima (8-neighbourhood), best first
    c = cost
    pad = np.pad(c, 1, constant_values=np.inf)
    mins = []
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            nb = pad[i : i + 3, j : j + 3]
            if np.isfinite(c[i, j]) and c[i, j] <= nb.min():
                mins.append((c[i, j], i, j))
    mins.sort()
    for v, i, j in mins[:n_minima]:
        p = geodetic_to_ecef(math.radians(lats[i]), math.radians(lons[j]), height_m)
        gr.minima.append(Hypothesis(p, f"grid:{lats[i]:.2f},{lons[j]:.2f}", float(v)))
    return gr


# ---- resolution -------------------------------------------------------------------------------
@dataclass
class InitResult:
    best: BatchLSResult
    solutions: list[tuple[Hypothesis, BatchLSResult]]
    resolved: bool
    delta_chi2: float  # second-best minus best (inf if only one distinct solution)


def resolve(
    hypotheses: Sequence[Hypothesis],
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    opts: StaticOptions | None = None,
    delta_chi2: float = 25.0,
    same_solution_m: float = 1000.0,
) -> InitResult:
    if not hypotheses:
        raise ValueError("no hypotheses")
    sols = [(h, solve_static(batch, sat_pos, sat_vel, h.pos_ecef, opts)) for h in hypotheses]
    sols.sort(key=lambda s: s[1].chi2)
    distinct: list[tuple[Hypothesis, BatchLSResult]] = []
    for h, r in sols:
        if all(np.linalg.norm(r.pos_ecef - d[1].pos_ecef) > same_solution_m for d in distinct):
            distinct.append((h, r))
    gap = distinct[1][1].chi2 - distinct[0][1].chi2 if len(distinct) > 1 else math.inf
    return InitResult(distinct[0][1], distinct, gap >= delta_chi2, float(gap))


def batch_with_states(
    obs: Sequence[Observation], records: Sequence[TleRecord]
) -> tuple[ObservationBatch, F64, F64]:
    """ObservationBatch plus per-row satellite ECEF states from the TLEs named in ``obs``."""
    batch = ObservationBatch.from_observations(obs)
    by = {r.name: r for r in records}
    missing = [s for s in batch.sat_ids if s not in by]
    if missing:
        raise ValueError(f"no TLE for {missing}")
    prop = propagate_itrs([by[s] for s in batch.sat_ids], batch.grid())
    return batch, gather(prop.pos_m, batch), gather(prop.vel_mps, batch)


def epoch_of(batch: ObservationBatch) -> TimeTag:
    return batch.start
