"""Monte Carlo runners that tie scenario -> simulation -> estimator -> metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_enu_matrix, geodetic_to_ecef
from leo_pnt.estimation.batch_ls import StaticOptions, fisher_information, solve_static
from leo_pnt.estimation.models import StateLayout, gather, static_layout
from leo_pnt.estimation.observability import crlb, mean_chi2_test, nees
from leo_pnt.sim.measurement_sim import SimGeometry, add_noise, build_geometry
from leo_pnt.sim.monte_carlo import run_seeds, summarize
from leo_pnt.sim.scenario import ScenarioConfig, build

F64 = NDArray[np.float64]


def truth_state(layout: StateLayout, geom: SimGeometry) -> F64:
    x = np.zeros(layout.size)
    x[layout["pos"]] = geom.receiver.pos_m[0]
    for name, sl in layout.blocks.items():
        if name.startswith("drift:"):
            fe = name.split(":", 1)[1]
            x[sl] = C * (geom.receiver.clock_drift[0] + geom.receiver.frontend_lo_offset.get(fe, 0.0))
        elif name.startswith("bias:"):
            x[sl] = C * geom.receiver.clock_bias_s[0]
        elif name.startswith("df:"):
            sid = name.split(":", 1)[1]
            x[sl] = C * geom.sat_freq_offset[geom.batch.sat_ids.index(sid)]
    return x


@dataclass(frozen=True)
class StaticMCResult:
    metrics: dict[str, Any]
    err_enu: F64  # (n_runs, 3)
    crlb_enu: F64  # (3, 3)
    nees: F64
    converged: NDArray[np.bool_]


def run_static_batch(cfg: ScenarioConfig, root: Path, runs: int | None = None) -> StaticMCResult:
    grid, groups, site, rx = build(cfg, root)
    rng0 = np.random.default_rng(cfg.monte_carlo.seed)
    df = np.concatenate(
        [
            rng0.normal(0.0, g.sat_freq_offset_sigma, len(eph.sat_ids))
            for g, eph in zip(cfg.groups, (gr.ephemeris for gr in groups), strict=True)
        ]
    )
    geom = build_geometry(groups, grid, rx, df)
    b = geom.batch
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    est = cfg.estimator
    opts = StaticOptions(
        estimate_sat_freq=est.estimate_sat_freq,
        sat_freq_prior_sigma=est.sat_freq_prior_sigma,
        height_constraint_m=site.height_m if est.height_constraint_sigma_m else None,
        height_sigma_m=est.height_constraint_sigma_m or 5.0,
    )
    layout = static_layout(b, estimate_sat_freq=est.estimate_sat_freq)
    x_true = truth_state(layout, geom)
    info = fisher_information(b, sp, sv, x_true, layout, opts)
    cov_crlb = crlb(info)
    rot = ecef_to_enu_matrix(site.lat_rad, site.lon_rad)
    crlb_enu = rot @ cov_crlb[layout["pos"], layout["pos"]] @ rot.T

    n_runs = runs or cfg.monte_carlo.runs
    errs, nes, conv, chi2s = [], [], [], []
    for seed in run_seeds(cfg.monte_carlo.seed, n_runs):
        rng = np.random.default_rng(seed)
        noisy = add_noise(geom, rng)
        dh = rng.normal(size=2) * est.init_horizontal_sigma_m
        dv = rng.normal() * est.init_vertical_sigma_m
        x0 = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m) + rot.T @ np.array(
            [dh[0], dh[1], dv]
        )
        res = solve_static(noisy, sp, sv, x0, opts, layout=layout)
        e_ecef = res.pos_ecef - x_true[layout["pos"]]
        errs.append(rot @ e_ecef)
        nes.append(float(nees(e_ecef[None], res.pos_cov)[0]))
        ok = res.success and np.linalg.norm(e_ecef) < 1e4
        conv.append(ok)
        chi2s.append(res.chi2 / res.dof)
    err = np.array(errs)
    ne = np.array(nes)
    cv = np.array(conv)
    good = err[cv]
    h_err = np.linalg.norm(good[:, :2], axis=1)
    test = mean_chi2_test(ne[cv], 3)
    metrics: dict[str, Any] = {
        "scenario": cfg.name,
        "estimator": "batch_ls",
        "n_runs": n_runs,
        "n_converged": int(cv.sum()),
        "n_obs": len(b),
        "n_sats_used": int(np.unique(b.sat).size),
        "n_states": layout.size,
        "state_names": layout.names(),
        "horizontal_error_m": summarize(h_err),
        "vertical_error_m": summarize(np.abs(good[:, 2])),
        "error_3d_m": summarize(np.linalg.norm(good, axis=1)),
        "mc_rms_enu_m": np.sqrt(np.mean(good**2, axis=0)).tolist(),
        "mc_mean_enu_m": good.mean(axis=0).tolist(),
        "crlb_sigma_enu_m": np.sqrt(np.diag(crlb_enu)).tolist(),
        "rms_over_crlb_enu": (np.sqrt(np.mean(good**2, axis=0)) / np.sqrt(np.diag(crlb_enu))).tolist(),
        "nees_test_95": {"mean": test.mean, "lower": test.lower, "upper": test.upper, "passed": test.passed},
        "mean_reduced_chi2": float(np.mean(chi2s)),
    }
    return StaticMCResult(metrics, err, crlb_enu, ne, cv)
