"""LEO-to-LEO scenario: a CubeSat receiver in a low orbit positions itself from higher satellites.

Brief Week 11 ("LEO-to-LEO CubeSat scenario"). The receiver flies a 500 km class orbit; the
transmitters are GNSS (MEO) and/or the dedicated LEO-PNT shells (1200 km), which are above it.
Truth orbit: ECEF two-body + J2 plus a constant drag deceleration the filter does not model
(:mod:`leo_pnt.orbits.ecef_dynamics`). Filter: the project EKF with the ``orbit`` motion model and
white acceleration noise. SIMULATED; all signal and error parameters are ASSUMPTIONS in the config.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from leo_pnt.core.constants import C
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.estimation.ekf import EKF, EKFConfig, ekf_layout
from leo_pnt.estimation.models import K_DOP, K_PR, gather
from leo_pnt.orbits.ecef_dynamics import circular_orbit_state, propagate
from leo_pnt.sim.clocks import PROFILES, simulate_clock
from leo_pnt.sim.measurement_sim import ReceiverTruth, SignalGroup, build_geometry
from leo_pnt.sim.monte_carlo import run_seeds, summarize
from leo_pnt.sim.scenario import GroupCfg, group_ephemeris

F64 = NDArray[np.float64]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrbitCfg(_M):
    altitude_km: float = 500.0
    inclination_deg: float = 97.4
    raan_deg: float = 0.0
    arg_lat_deg: float = 0.0
    drag_mps2: float = 2e-6  # unmodelled along-track deceleration in the truth (ASSUMPTION)


class CubeSatCfg(_M):
    name: str
    start_utc: str
    duration_s: float = 5400.0
    rate_hz: float = 0.1
    orbit: OrbitCfg = Field(default_factory=OrbitCfg)
    groups: list[GroupCfg]
    oscillator: str = "TCXO"
    q_acc: float = 1e-9  # filter white-acceleration PSD [m^2/s^3]
    init_pos_sigma_m: float = 1000.0
    init_vel_sigma_mps: float = 1.0
    init_clock_bias_sigma_s: float = 1e-4
    # Filter-side pseudorange sigma inflation: the filter's PR variance becomes
    # sigma^2 + k * gm_sigma^2 (k = 0: the filter ignores the correlated error; a tuning choice).
    filter_pr_gm_inflation: float = 0.0
    runs: int = 20
    seed: int = 11


def _ric(r: F64, v: F64) -> F64:
    """Rows: radial, in-track, cross-track unit vectors (ECEF velocity, adequate for errors)."""
    ur = r / np.linalg.norm(r)
    uc = np.cross(r, v)
    uc /= np.linalg.norm(uc)
    return np.stack([ur, np.cross(uc, ur), uc])


def _gm_errors(rng: np.random.Generator, n: int, dt: float, sigma: float, tau: float) -> F64:
    a = math.exp(-dt / tau)
    e = np.empty(n)
    e[0] = rng.normal(0, sigma)
    w = rng.normal(0, sigma * math.sqrt(1 - a * a), n)
    for k in range(1, n):
        e[k] = a * e[k - 1] + w[k]
    return e


def truth_trajectory(o: OrbitCfg, t: F64) -> F64:
    s0 = circular_orbit_state(o.altitude_km * 1e3, o.inclination_deg, o.raan_deg, o.arg_lat_deg)
    traj = np.empty((t.size, 6))
    traj[0] = s0
    for k in range(1, t.size):
        traj[k] = propagate(traj[k - 1], float(t[k] - t[k - 1]), drag_mps2=o.drag_mps2)
    return traj


def run_cubesat(cfg: CubeSatCfg, root: Path, runs: int | None = None) -> dict[str, Any]:
    start = TimeTag.from_iso(cfg.start_utc)
    grid = UtcGrid.build(start, cfg.duration_s, 1.0 / cfg.rate_hz)
    t = grid.offsets_s()
    traj = truth_trajectory(cfg.orbit, t)
    groups = [
        SignalGroup(
            g.name,
            group_ephemeris(g, start, root),
            g.carrier_hz,
            tuple(g.kinds),
            dict(g.sigma),
            g.frontend,
            float(np.deg2rad(g.min_elevation_deg)),
        )
        for g in cfg.groups
    ]
    zero = ReceiverTruth(traj[:, :3], traj[:, 3:], np.zeros(t.size), np.zeros(t.size))
    geom = build_geometry(groups, grid, zero)
    b0 = geom.batch
    sp, sv = gather(geom.sat_pos, b0), gather(geom.sat_vel, b0)
    row_group = np.array([b0.constellations[j] for j in b0.sat])
    osc = PROFILES[cfg.oscillator]
    lay = ekf_layout(b0, set())
    ecfg = EKFConfig(
        motion="orbit",
        q_acc=cfg.q_acc,
        oscillator=osc,
        init_pos_sigma_m=cfg.init_pos_sigma_m,
        init_vel_sigma_mps=cfg.init_vel_sigma_mps,
        init_drift_sigma_mps=C * osc.initial_offset_sigma,
        init_bias_sigma_m=C * cfg.init_clock_bias_sigma_s,
        gate_p=0.0,
    )
    p0 = EKF(lay, ecfg, np.zeros(lay.size)).initial_covariance()
    chol = np.linalg.cholesky(p0)
    fes = sorted({g.frontend for g in cfg.groups})
    ep = np.unique(b0.t_idx)
    pos_i = np.arange(lay["pos"].start, lay["pos"].stop)
    vel_i = np.arange(lay["vel"].start, lay["vel"].stop)
    dt = float(t[1] - t[0])
    err_ric: list[F64] = []
    err_v: list[F64] = []
    nees_pos: list[F64] = []
    sig3: list[F64] = []
    n_runs = runs or cfg.runs
    ric = np.array([_ric(traj[k, :3], traj[k, 3:]) for k in ep])
    for seed in run_seeds(cfg.seed, n_runs):
        rng = np.random.default_rng(seed)
        clocks = {
            fe: simulate_clock(
                osc,
                t,
                rng,
                np.array(
                    [rng.normal(0, cfg.init_clock_bias_sigma_s), rng.normal(0, osc.initial_offset_sigma)]
                ),
            )
            for fe in fes
        }
        val = b0.value.copy()
        for fe in fes:
            if fe not in b0.frontends:
                continue
            m = b0.frontend == b0.frontends.index(fe)
            dop = m & (b0.kind == K_DOP)
            val[dop] += -(b0.carrier_hz[dop] / C) * C * clocks[fe][b0.t_idx[dop], 1]
            pr = m & (b0.kind == K_PR)
            val[pr] += C * clocks[fe][b0.t_idx[pr], 0]
        for g in cfg.groups:
            if g.pr_gm_sigma_m <= 0:
                continue
            prg = (row_group == g.name) & (b0.kind == K_PR)
            for j in np.unique(b0.sat[prg]):
                e = _gm_errors(rng, t.size, dt, g.pr_gm_sigma_m, g.pr_gm_tau_s)
                mm = prg & (b0.sat == j)
                val[mm] += e[b0.t_idx[mm]]
        noisy = b0.with_values(val + rng.normal(size=val.size) * b0.sigma)
        if cfg.filter_pr_gm_inflation > 0:
            sig_f = b0.sigma.copy()
            for g in cfg.groups:
                prg = (row_group == g.name) & (b0.kind == K_PR)
                sig_f[prg] = np.sqrt(sig_f[prg] ** 2 + cfg.filter_pr_gm_inflation * g.pr_gm_sigma_m**2)
            noisy = dataclasses.replace(noisy, sigma=sig_f)
        xt = np.zeros((t.size, lay.size))
        xt[:, lay["pos"]] = traj[:, :3]
        xt[:, lay["vel"]] = traj[:, 3:]
        for name, sl in lay.blocks.items():
            if name.startswith("drift:"):
                xt[:, sl.start] = C * clocks[name.split(":", 1)[1]][:, 1]
            elif name.startswith("bias:"):
                xt[:, sl.start] = C * clocks[name.split(":")[1]][:, 0]
        x0 = xt[0] + chol @ rng.normal(size=lay.size)
        f = EKF(lay, ecfg, x0, p0.copy())
        f.t = float(t[0])
        res = f.run(noisy, sp, sv)
        _, xs, ps = res.arrays()
        e_p = xs[:, pos_i] - xt[ep][:, pos_i]
        e_v = xs[:, vel_i] - xt[ep][:, vel_i]
        err_ric.append(np.einsum("kij,kj->ki", ric, e_p))
        err_v.append(np.linalg.norm(e_v, axis=1))
        pp = ps[:, pos_i[0] : pos_i[-1] + 1, pos_i[0] : pos_i[-1] + 1]
        nees_pos.append(np.einsum("ki,ki->k", e_p, np.linalg.solve(pp, e_p[..., None])[..., 0]))
        sig3.append(np.sqrt(np.einsum("kii->k", pp)))
    er = np.array(err_ric)
    e3 = np.linalg.norm(er, axis=2)
    tt = t[ep]
    after = tt >= 1800.0
    p95 = np.percentile(e3, 95, axis=0)
    conv = next((float(tt[i]) for i in range(tt.size) if np.all(p95[i:] < 10.0)), None)
    vis = {
        g.name: float(
            np.mean([np.unique(b0.sat[(b0.t_idx == k) & (row_group == g.name)]).size for k in range(t.size)])
        )
        for g in cfg.groups
    }
    step = max(1, tt.size // 400)
    ev = np.array(err_v)
    return {
        "scenario": cfg.name,
        "n_runs": n_runs,
        "n_epochs_with_obs": int(ep.size),
        "n_epochs": int(t.size),
        "states": lay.names(),
        "mean_visible_satellites": vis,
        "pos_err_3d_after_30min_m": summarize(e3[:, after].ravel()) if after.any() else None,
        "pos_err_ric_rms_after_30min_m": {
            c: float(np.sqrt(np.mean(er[:, after, i] ** 2)))
            for i, c in enumerate(("radial", "in_track", "cross_track"))
        }
        if after.any()
        else None,
        "vel_err_3d_after_30min_mps": summarize(ev[:, after].ravel()) if after.any() else None,
        "final_pos_err_3d_m": summarize(e3[:, -1]),
        "convergence_time_p95_below_10m_s": conv,
        "mean_pos_nees_after_30min": float(np.mean(np.array(nees_pos)[:, after])) if after.any() else None,
        "series": {
            "t_s": tt[::step].tolist(),
            "pos_err_p50_m": np.percentile(e3, 50, axis=0)[::step].tolist(),
            "pos_err_p95_m": p95[::step].tolist(),
            "pos_sigma_mean_m": np.mean(np.array(sig3), axis=0)[::step].tolist(),
        },
        "truth_model": {
            "orbit": cfg.orbit.model_dump(),
            "dynamics": "ECEF two-body + J2 + constant drag (RK4, 10 s steps)",
        },
        "filter_model": {"motion": "orbit (two-body + J2, no drag)", "q_acc": cfg.q_acc},
    }
