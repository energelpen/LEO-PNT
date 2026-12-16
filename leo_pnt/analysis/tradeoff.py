"""Constellation trade study (brief Section 9): visibility, range-DOP and Doppler-DOP, link margin.

All geometry is in ITRS (Earth-fixed), so receiver points are fixed and satellite velocities are
Earth-relative, which is what a static receiver's Doppler sees.

* **PDOP** (range geometry): rows ``[-u, 1]`` (line of sight and receiver clock bias).
* **Doppler-DOP** (instantaneous, static receiver): the derivative of the range rate with
  respect to the receiver position is ``-(v - (v.u) u) / rho`` (``v`` the satellite's
  Earth-relative velocity, ``u`` the line of sight); with a clock-drift column this gives
  rows ``[-(v - (v.u) u)/rho, 1]``. ``DDOP = sqrt(trace(pos block of (H^T H)^-1))`` in
  metres of position per (m/s) of range-rate noise. Snapshot Doppler positioning needs at
  least four satellites; with fewer, the epoch is "unavailable" for that metric (multi-epoch
  filtering, as in Weeks 5-8, works with fewer).

Grid points are weighted by area (cos latitude). Statistics are over all (point, epoch) pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import WGS84_A
from leo_pnt.core.frames import geodetic_to_ecef

F64 = NDArray[np.float64]
BIG = 1e9


@dataclass(frozen=True)
class Grid:
    lat_rad: F64
    lon_rad: F64
    ecef_m: F64  # (n, 3)
    up: F64  # (n, 3) local vertical (geodetic normal)
    weight: F64  # (n,), sums to 1

    @classmethod
    def build(cls, step_deg: float, max_lat_deg: float = 90.0) -> Grid:
        lats = np.arange(-90 + step_deg / 2, 90, step_deg)
        lats = lats[np.abs(lats) <= max_lat_deg]
        lons = np.arange(-180 + step_deg / 2, 180, step_deg)
        la2, lo2 = np.meshgrid(np.radians(lats), np.radians(lons), indexing="ij")
        la: F64 = la2.ravel()
        lo: F64 = lo2.ravel()
        ecef = np.array([geodetic_to_ecef(a, b, 0.0) for a, b in zip(la, lo, strict=True)])
        up = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
        w = np.cos(la)
        return cls(la, lo, ecef, up, w / w.sum())


def _dops(h: F64, ok: NDArray[np.bool_]) -> F64:
    """sqrt(trace of the 3x3 position block of (H^T H)^-1); BIG where singular or unavailable.

    ``h`` (..., n_sat, 4) with rows zeroed for satellites not in view."""
    a = np.einsum("...si,...sj->...ij", h, h)
    out = np.full(a.shape[:-2], BIG)
    good = ok & (np.linalg.cond(a) < 1e12)
    if good.any():
        inv = np.linalg.inv(a[good])
        out[good] = np.sqrt(np.clip(np.einsum("...ii->...", inv[..., :3, :3]), 0, None))
    return out


def epoch_metrics(
    sat_pos: F64, sat_vel: F64, grid: Grid, mask_deg: float
) -> tuple[NDArray[np.int64], F64, F64]:
    """Visible count, PDOP and Doppler-DOP at every grid point for one epoch.

    ``sat_pos``/``sat_vel`` (n_sat, 3) in ITRS."""
    d = sat_pos[None, :, :] - grid.ecef_m[:, None, :]  # (n, s, 3)
    rho = np.linalg.norm(d, axis=-1)
    u = d / rho[..., None]
    sin_el = np.einsum("nsi,ni->ns", u, grid.up)
    vis = sin_el >= math.sin(math.radians(mask_deg))
    n_vis = vis.sum(axis=1)
    hp = np.concatenate([-u, np.ones((*rho.shape, 1))], -1) * vis[..., None]
    v = np.broadcast_to(sat_vel[None], d.shape)
    vperp = (v - np.einsum("nsi,nsi->ns", v, u)[..., None] * u) / rho[..., None]
    hd = np.concatenate([-vperp, np.ones((*rho.shape, 1))], -1) * vis[..., None]
    # scale Doppler rows so the clock column and the geometry are comparable before the
    # inversion (does not change the DOP: the clock column is a nuisance parameter)
    ok = n_vis >= 4
    return n_vis, _dops(hp, ok), _dops(hd, ok)


def coverage(
    pos: F64, vel: F64, grid: Grid, mask_deg: float = 10.0, lat_limit_deg: float | None = None
) -> dict[str, Any]:
    """Statistics over epochs for ITRS states ``pos``/``vel`` (n_sat, n_time, 3)."""
    w = grid.weight.copy()
    if lat_limit_deg is not None:
        w = w * (np.abs(np.degrees(grid.lat_rad)) <= lat_limit_deg)
        w = w / w.sum()
    nv, pd, dd = [], [], []
    for k in range(pos.shape[1]):
        a, b, c = epoch_metrics(pos[:, k], vel[:, k], grid, mask_deg)
        nv.append(a)
        pd.append(b)
        dd.append(c)
    n_vis = np.array(nv)  # (t, n)
    pdop = np.array(pd)
    ddop = np.array(dd)
    ww = np.broadcast_to(w, n_vis.shape).ravel()
    sel = ww > 0

    def wq(x: F64, q: float) -> float:
        xs = x.ravel()[sel]
        wsel = ww[sel]
        o = np.argsort(xs)
        cw = np.cumsum(wsel[o])
        return float(xs[o][np.searchsorted(cw, q * cw[-1])])

    def frac(m: NDArray[np.bool_]) -> float:
        return float(np.sum(ww[sel] * m.ravel()[sel]) / np.sum(ww[sel]))

    min_per_point = n_vis.min(axis=0)
    out = {
        "mask_deg": mask_deg,
        "lat_limit_deg": lat_limit_deg,
        "mean_visible": float(np.sum(ww[sel] * n_vis.ravel()[sel]) / np.sum(ww[sel])),
        "min_visible": int(np.min(min_per_point[w > 0])),
        "p_ge1": frac(n_vis >= 1),
        "p_ge2": frac(n_vis >= 2),
        "p_ge4": frac(n_vis >= 4),
        "p_ge6": frac(n_vis >= 6),
        "pdop_median": wq(pdop, 0.5),
        "pdop_p95": wq(pdop, 0.95),
        "ddop_median": wq(ddop, 0.5),
        "ddop_p95": wq(ddop, 0.95),
        "gap_max_s": None,
    }
    return out


def max_gap_s(n_vis: NDArray[np.int64], step_s: float, need: int = 1) -> float:
    """Longest run of epochs with fewer than ``need`` satellites, per point; returns the max."""
    bad = n_vis < need
    best = 0
    for j in range(bad.shape[1]):
        run = 0
        for b in bad[:, j]:
            run = run + 1 if b else 0
            best = max(best, run)
    return best * step_s


def slant_range_m(alt_m: float, el_deg: float) -> float:
    """Slant range to a satellite at altitude ``alt_m`` seen at elevation ``el_deg`` (sphere)."""
    r = WGS84_A + alt_m
    e = math.radians(el_deg)
    return math.sqrt(r * r - (WGS84_A * math.cos(e)) ** 2) - WGS84_A * math.sin(e)


def cn0_at_elevation(
    alt_m: float,
    el_deg: float,
    freq_hz: float,
    eirp_dbw: float,
    g_rx_dbi: float,
    t_sys_k: float,
    loss_db: float,
) -> float:
    """C/N0 [dB-Hz] for an isotropic-pattern link budget at one elevation."""
    rng = slant_range_m(alt_m, el_deg)
    fspl = 20 * math.log10(4 * math.pi * rng * freq_hz / 299792458.0)
    return eirp_dbw - fspl + g_rx_dbi - loss_db - 10 * math.log10(1.380649e-23 * t_sys_k)


def pareto_front(points: F64) -> NDArray[np.bool_]:
    """Non-dominated mask for minimisation of every column."""
    n = points.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(points <= points[i], axis=1) & np.any(points < points[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep
