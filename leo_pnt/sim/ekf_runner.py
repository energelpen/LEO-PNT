"""Week 5 Monte Carlo: EKF v1 vs RTS smoother vs static batch LS, with NEES/NIS consistency.

Truth per run (all SIMULATED):

* receiver static at the scenario site;
* one independent oscillator per front end (``estimator.oscillator`` profile, :mod:`sim.clocks`):
  fractional frequency ``y(t)`` (random walk, initial value drawn from the profile's offset
  sigma) and bias ``x(t)``; front-end LO offsets from ``receiver.lo_offsets`` add to ``y``;
* per-satellite transmit-frequency offsets drawn once per scenario seed (``sat_freq_offset_sigma``);
* white Gaussian measurement noise with each group's sigma.

The geometry (range, range rate, Doppler rate) is computed once with a zero clock and the clock
terms are added per run in closed form (exactly the measurement model of
:mod:`estimation.models`). The EKF's initial state is drawn from its own prior, so NEES/NIS can
be tested against chi-square bounds (Bar-Shalom, Li & Kirubarajan, 2001, Sec. 5.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_enu_matrix, geodetic_to_ecef
from leo_pnt.estimation.batch_ls import StaticOptions, solve_static
from leo_pnt.estimation.ekf import EKF, EKFConfig, ekf_layout, rts_smooth
from leo_pnt.estimation.models import K_DOP, K_PR, K_PRR, StateLayout, gather, static_layout
from leo_pnt.sim.clocks import PROFILES, simulate_clock
from leo_pnt.sim.measurement_sim import ObservationBatch, ReceiverTruth, build_geometry
from leo_pnt.sim.monte_carlo import run_seeds, summarize
from leo_pnt.sim.scenario import ScenarioConfig, build

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class EKFMCResult:
    metrics: dict[str, Any]
    t_s: F64  # (n_ep,)
    nees_ekf: F64  # (runs, n_ep) full-state NEES (velocity excluded for a static receiver)
    nees_rts: F64
    nis: F64  # (runs, n_ep)
    nis_dof: F64  # (runs, n_ep)
    err_enu_ekf: F64  # (runs, n_ep, 3)
    sig_enu_ekf: F64  # (runs, n_ep, 3)
    err_enu_rts: F64  # (runs, n_ep, 3)
    sig_enu_rts: F64
    err_enu_batch: F64  # (runs, 3)
    nees_dof: int


def _truth_matrix(
    lay: StateLayout, pos: F64, b: ObservationBatch, clocks: dict[str, F64], lo: dict[str, float], df: F64
) -> F64:
    """Truth state at every epoch, (n_ep, n)."""
    n_ep = b.epochs_s.size
    x = np.zeros((n_ep, lay.size))
    x[:, lay["pos"]] = pos
    for name, sl in lay.blocks.items():
        if name.startswith("drift:"):
            fe = name.split(":", 1)[1]
            x[:, sl.start] = C * (clocks[fe][:, 1] + lo.get(fe, 0.0))
        elif name.startswith("bias:"):
            fe = name.split(":")[1]
            x[:, sl.start] = C * clocks[fe][:, 0]
        elif name.startswith("df:"):
            x[:, sl.start] = C * df[b.sat_ids.index(name.split(":", 1)[1])]
    return x


def _band(total_dof: F64, n: int, p: float = 0.95) -> tuple[F64, F64]:
    a = (1 - p) / 2
    lo: F64 = chi2.ppf(a, total_dof) / n
    hi: F64 = chi2.ppf(1 - a, total_dof) / n
    return lo, hi


def run_ekf_mc(cfg: ScenarioConfig, root: Path, runs: int | None = None) -> EKFMCResult:
    grid, groups, site, _ = build(cfg, root)
    est = cfg.estimator
    osc = PROFILES[est.oscillator]
    rng0 = np.random.default_rng(cfg.monte_carlo.seed)
    df = np.concatenate(
        [
            rng0.normal(0.0, g.sat_freq_offset_sigma, len(gr.ephemeris.sat_ids))
            for g, gr in zip(cfg.groups, groups, strict=True)
        ]
    )
    site_ecef = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    t_ep = grid.offsets_s()
    zero = ReceiverTruth.static(site_ecef, len(grid), 0.0, 0.0, t_ep)
    lo = dict(cfg.receiver.lo_offsets)
    geom = build_geometry(
        groups, grid, ReceiverTruth(zero.pos_m, zero.vel_mps, zero.clock_bias_s, zero.clock_drift, lo), df
    )
    b0 = geom.batch
    sp, sv = gather(geom.sat_pos, b0), gather(geom.sat_vel, b0)
    rot = ecef_to_enu_matrix(site.lat_rad, site.lon_rad)

    df_cons = {g.name for g in cfg.groups if g.sat_freq_offset_sigma > 0}
    lay = ekf_layout(b0, df_cons)
    ekf_cfg = EKFConfig(
        motion=est.motion,
        oscillator=osc,
        q_sat=est.sat_freq_rw_psd,
        init_pos_sigma_m=est.init_horizontal_sigma_m,
        init_drift_sigma_mps=C * osc.initial_offset_sigma,
        init_bias_sigma_m=C * est.init_clock_bias_sigma_s,
        gate_p=est.nis_gate_p,
    )
    sig_df = {g.name: g.sat_freq_offset_sigma for g in cfg.groups}
    p0 = EKF(lay, ekf_cfg, np.zeros(lay.size)).initial_covariance()
    for name, sl in lay.blocks.items():
        if name.startswith("df:"):
            sid = name.split(":", 1)[1]
            p0[sl, sl] = (C * sig_df[b0.constellations[b0.sat_ids.index(sid)]]) ** 2
    est_idx = np.array([i for i in range(lay.size) if not (lay["vel"].start <= i < lay["vel"].stop)])
    fes = sorted({g.frontend for g in cfg.groups})
    rows_fe = {fe: b0.frontend == b0.frontends.index(fe) for fe in fes if fe in b0.frontends}

    bl = static_layout(b0, estimate_sat_freq=bool(df_cons))
    b_opts = StaticOptions(
        estimate_sat_freq=bool(df_cons),
        sat_freq_prior_sigma=max([g.sat_freq_offset_sigma for g in cfg.groups] + [1e-12]),
    )

    n_runs = runs or cfg.monte_carlo.runs
    n_ep = int(np.unique(b0.t_idx).size)
    out_nees: list[F64] = []
    out_nees_s: list[F64] = []
    out_nis: list[F64] = []
    out_dof: list[F64] = []
    e_ekf: list[F64] = []
    s_ekf: list[F64] = []
    e_rts: list[F64] = []
    s_rts: list[F64] = []
    e_bat: list[F64] = []
    chi_b: list[float] = []
    rej: list[int] = []
    for seed in run_seeds(cfg.monte_carlo.seed, n_runs):
        rng = np.random.default_rng(seed)
        clocks = {
            fe: simulate_clock(
                osc,
                t_ep,
                rng,
                np.array(
                    [rng.normal(0, est.init_clock_bias_sigma_s), rng.normal(0, osc.initial_offset_sigma)]
                ),
            )
            for fe in fes
        }
        val = b0.value.copy()
        for fe, m in rows_fe.items():
            y = clocks[fe][b0.t_idx, 1]
            dop = m & (b0.kind == K_DOP)
            val[dop] += -(b0.carrier_hz[dop] / C) * C * y[dop]
            prr = m & (b0.kind == K_PRR)
            val[prr] += C * y[prr]
            pr = m & (b0.kind == K_PR)
            val[pr] += C * clocks[fe][b0.t_idx[pr], 0]
        noisy = b0.with_values(val + rng.normal(size=val.size) * b0.sigma)
        xt = _truth_matrix(lay, site_ecef, b0, clocks, lo, df)
        x0 = xt[0] + np.sqrt(np.diag(p0)) * rng.normal(size=lay.size)
        x0[lay["vel"]] = 0.0
        f = EKF(lay, ekf_cfg, x0, p0.copy())
        res = f.run(noisy, sp, sv)
        ti = np.unique(b0.t_idx)
        _, xs, ps = res.arrays()
        xr, pr_s = rts_smooth(res)
        xt_e = xt[ti]
        ix = np.ix_(est_idx, est_idx)
        for xx, pp, store in ((xs, ps, out_nees), (xr, pr_s, out_nees_s)):
            e = (xx - xt_e)[:, est_idx]
            store.append(np.einsum("ki,ki->k", e, np.linalg.solve(pp[:, ix[0], ix[1]], e[..., None])[..., 0]))
        out_nis.append(np.array(res.history.nis))
        out_dof.append(np.array(res.history.n_used, dtype=np.float64))
        rej.append(int(sum(res.history.n_rejected)))
        ps_pos = lay["pos"]
        for xx, pp, es, ss in ((xs, ps, e_ekf, s_ekf), (xr, pr_s, e_rts, s_rts)):
            err = (xx[:, ps_pos] - site_ecef) @ rot.T
            cov = rot @ pp[:, ps_pos, ps_pos] @ rot.T
            es.append(err)
            ss.append(np.sqrt(np.einsum("kii->ki", cov)))
        bx0 = x0[lay["pos"]]
        br = solve_static(noisy, sp, sv, bx0, b_opts, layout=bl)
        e_bat.append(rot @ (br.pos_ecef - site_ecef))
        chi_b.append(br.chi2 / br.dof)

    nees_e = np.array(out_nees)
    nees_s = np.array(out_nees_s)
    nis = np.array(out_nis)
    dof = np.array(out_dof)
    t = t_ep[np.unique(b0.t_idx)]
    nd = est_idx.size
    lo_b, hi_b = _band(np.full(n_ep, nd * n_runs), n_runs)
    mean_nees = nees_e.mean(axis=0)
    mean_nees_s = nees_s.mean(axis=0)
    ok_dof = np.nansum(np.where(np.isfinite(nis), dof, 0.0), axis=0)
    sum_nis = np.nansum(nis, axis=0)
    valid = ok_dof > 0
    lo_n, hi_n = _band(ok_dof[valid], 1)
    ee, er, eb = np.array(e_ekf), np.array(e_rts), np.array(e_bat)
    se, sr = np.array(s_ekf), np.array(s_rts)

    def h(e: F64) -> F64:
        out: F64 = np.hypot(e[..., 0], e[..., 1])
        return out

    metrics: dict[str, Any] = {
        "scenario": cfg.name,
        "estimators": ["ekf_v1", "rts", "batch_ls"],
        "n_runs": n_runs,
        "n_epochs": n_ep,
        "n_obs": len(b0),
        "states": lay.names(),
        "oscillator": {
            "name": osc.name,
            "h0": osc.h0,
            "h_m2": osc.h_m2,
            "initial_offset_sigma": osc.initial_offset_sigma,
            "source": osc.source,
        },
        "nees": {
            "dof": nd,
            "band_95": [float(lo_b[0]), float(hi_b[0])],
            "ekf_fraction_epochs_in_band": float(np.mean((mean_nees >= lo_b) & (mean_nees <= hi_b))),
            "ekf_time_avg_over_dof": float(mean_nees.mean() / nd),
            "rts_fraction_epochs_in_band": float(np.mean((mean_nees_s >= lo_b) & (mean_nees_s <= hi_b))),
            "rts_time_avg_over_dof": float(mean_nees_s.mean() / nd),
        },
        "nis": {
            "fraction_epochs_in_band": float(np.mean((sum_nis[valid] >= lo_n) & (sum_nis[valid] <= hi_n))),
            "total_over_dof": float(np.sum(sum_nis[valid])) / float(np.sum(ok_dof[valid])),
            "rows_rejected_by_gate": int(sum(rej)),
        },
        "final_horizontal_error_m": {
            "ekf": summarize(h(ee[:, -1])),
            "rts": summarize(h(er[:, -1])),
            "batch_ls": summarize(h(eb)),
        },
        "initial_epoch_horizontal_error_m": {"ekf": summarize(h(ee[:, 0])), "rts": summarize(h(er[:, 0]))},
        "final_rms_enu_m": {
            "ekf": np.sqrt(np.mean(ee[:, -1] ** 2, axis=0)).tolist(),
            "rts": np.sqrt(np.mean(er[:, -1] ** 2, axis=0)).tolist(),
            "batch_ls": np.sqrt(np.mean(eb**2, axis=0)).tolist(),
        },
        "final_mean_sigma_enu_m": {
            "ekf": se[:, -1].mean(axis=0).tolist(),
            "rts": sr[:, -1].mean(axis=0).tolist(),
        },
        "batch_ls_mean_reduced_chi2": float(np.mean(chi_b)),
        "notes": "batch LS models a constant drift per front end; the truth oscillator is a random walk",
    }
    return EKFMCResult(metrics, t, nees_e, nees_s, nis, dof, ee, se, er, sr, eb, nd)
