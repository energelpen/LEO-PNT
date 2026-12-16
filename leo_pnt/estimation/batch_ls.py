"""Static batch least squares (Gauss-Newton / Levenberg-Marquardt via scipy).

Solves for receiver ECEF position plus clock/frequency states (see ``models.py``) from a whole
multi-pass :class:`ObservationBatch`. Optional priors: satellite frequency offsets and a height
constraint (barometer/DEM pseudo-measurement).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_enu_matrix, ecef_to_geodetic
from leo_pnt.estimation.models import StateLayout, predict, static_layout
from leo_pnt.sim.measurement_sim import ObservationBatch

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class StaticOptions:
    estimate_sat_freq: bool = False
    sat_freq_prior_sigma: float = 1e-8  # fractional (S prior = c * this, in m/s)
    height_constraint_m: float | None = None
    height_sigma_m: float = 5.0
    light_time: bool = True
    loss: str = "linear"  # or "huber" for robust re-weighting
    max_nfev: int = 100


@dataclass(frozen=True)
class BatchLSResult:
    layout: StateLayout
    x: F64
    cov: F64
    success: bool
    n_iter: int
    chi2: float
    dof: int
    residuals: F64  # normalised (z - h)/sigma at the solution

    @property
    def pos_ecef(self) -> F64:
        out: F64 = self.x[self.layout["pos"]]
        return out

    @property
    def pos_cov(self) -> F64:
        s = self.layout["pos"]
        out: F64 = self.cov[s, s]
        return out

    def enu_cov(self) -> F64:
        lat, lon, _ = ecef_to_geodetic(self.pos_ecef)
        r = ecef_to_enu_matrix(float(lat), float(lon))
        out: F64 = r @ self.pos_cov @ r.T
        return out


def _height_row(pos: F64) -> tuple[float, F64]:
    lat, lon, h = ecef_to_geodetic(pos)
    up = ecef_to_enu_matrix(float(lat), float(lon))[2]
    return float(h), up


def _system(
    layout: StateLayout,
    x: F64,
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    opts: StaticOptions,
    sat_clock_m: F64 | None,
) -> tuple[F64, F64]:
    h, big_h = predict(layout, x, batch, sat_pos, sat_vel, sat_clock_m, opts.light_time)
    w = 1.0 / batch.sigma
    res = [(batch.value - h) * w]
    jac = [big_h * w[:, None]]
    if opts.estimate_sat_freq:
        sig = C * opts.sat_freq_prior_sigma
        for name in layout.names():
            if name.startswith("df:"):
                col = layout[name].start
                row = np.zeros(layout.size)
                row[col] = 1.0 / sig
                res.append(np.array([-x[col] / sig]))
                jac.append(row[None])
    if opts.height_constraint_m is not None:
        hh, up = _height_row(x[layout["pos"]])
        row = np.zeros(layout.size)
        row[layout["pos"]] = up / opts.height_sigma_m
        res.append(np.array([(opts.height_constraint_m - hh) / opts.height_sigma_m]))
        jac.append(row[None])
    return np.concatenate(res), np.vstack(jac)


def solve_static(
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    x0_pos: F64,
    opts: StaticOptions | None = None,
    sat_clock_m: F64 | None = None,
    layout: StateLayout | None = None,
) -> BatchLSResult:
    """Static receiver solution. ``sat_pos``/``sat_vel`` are per-row (M, 3) ECEF states."""
    o = opts or StaticOptions()
    lay = layout or static_layout(batch, estimate_sat_freq=o.estimate_sat_freq)
    x0 = np.zeros(lay.size)
    x0[lay["pos"]] = x0_pos

    def fun(x: F64) -> F64:
        # least_squares minimises 0.5*||f||^2 with f = h - z (sign irrelevant), use -(z-h)
        return -_system(lay, x, batch, sat_pos, sat_vel, o, sat_clock_m)[0]

    def jac(x: F64) -> F64:
        return _system(lay, x, batch, sat_pos, sat_vel, o, sat_clock_m)[1]

    sol = least_squares(
        fun,
        x0,
        jac=jac,
        method="trf" if o.loss != "linear" else "lm",
        loss=o.loss,
        max_nfev=o.max_nfev,
        x_scale="jac",
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )
    res, big_j = _system(lay, sol.x, batch, sat_pos, sat_vel, o, sat_clock_m)
    info = big_j.T @ big_j
    try:
        cov = np.asarray(np.linalg.inv(info), dtype=np.float64)
    except np.linalg.LinAlgError:
        cov = np.asarray(np.linalg.pinv(info), dtype=np.float64)
    dof = max(res.size - lay.size, 1)
    return BatchLSResult(lay, sol.x, cov, bool(sol.success), int(sol.nfev), float(res @ res), dof, res)


def fisher_information(
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    x_true: F64,
    layout: StateLayout,
    opts: StaticOptions | None = None,
    sat_clock_m: F64 | None = None,
) -> F64:
    """Fisher information J = H^T R^-1 H (+ priors) at the true state."""
    o = opts or StaticOptions()
    _, big_j = _system(layout, x_true, batch, sat_pos, sat_vel, o, sat_clock_m)
    out: F64 = big_j.T @ big_j
    return out
