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

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from leo_pnt.channel.doppler import doppler_hz, doppler_rate_hz_s, range_rate
from leo_pnt.channel.ionosphere import IonoModel
from leo_pnt.core.constants import C
from leo_pnt.core.frames import ecef_to_enu_matrix, geodetic_to_ecef
from leo_pnt.estimation.batch_ls import StaticOptions, solve_static
from leo_pnt.estimation.ekf import EKF, EKFConfig, ekf_layout, mean_motions, rts_smooth
from leo_pnt.estimation.models import K_DOP, K_DOPR, K_PR, K_PRR, StateLayout, gather, static_layout
from leo_pnt.orbits.orbit_error import TleAgeErrorModel, apply_error, propagate_errors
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


def observables(b: ObservationBatch, sp: F64, sv: F64, r_rx: F64, lo: dict[str, float], df: F64) -> F64:
    """Noise-free, clock-free rows of ``b`` from per-row satellite states (as ``build_geometry``)."""
    rr = range_rate(sp, sv, np.broadcast_to(r_rx, sp.shape))
    lo_row = np.array([lo.get(b.frontends[f], 0.0) for f in b.frontend])
    prr = rr.rho_dot_mps + C * (lo_row - df[b.sat])
    out = np.zeros(len(b))
    k = b.kind
    out[k == K_DOP] = doppler_hz(prr, 1.0)[k == K_DOP] * b.carrier_hz[k == K_DOP]
    out[k == K_PRR] = prr[k == K_PRR]
    out[k == K_DOPR] = doppler_rate_hz_s(rr.rho_ddot_mps2, 1.0)[k == K_DOPR] * b.carrier_hz[k == K_DOPR]
    out[k == K_PR] = rr.rho_m[k == K_PR]
    return out


def iono_terms(b: ObservationBatch, sp: F64, sv: F64, r_rx: F64, model: IonoModel) -> F64:
    """Ionosphere contribution to each row (DOPPLER +f/c dI/dt, PRR -dI/dt, PR +I)."""
    lon = float(np.arctan2(r_rx[1], r_rx[0]))
    utc_h = b.start.sod / 3600.0 + b.t_s / 3600.0
    delay, rate = model.delay_and_rate(sp, sv, np.broadcast_to(r_rx, sp.shape), utc_h, lon, b.carrier_hz)
    out = np.zeros(len(b))
    k = b.kind
    out[k == K_DOP] = (b.carrier_hz / C * rate)[k == K_DOP]
    out[k == K_PRR] = -rate[k == K_PRR]
    out[k == K_PR] = delay[k == K_PR]
    return out


def _truth_matrix(
    lay: StateLayout,
    pos: F64,
    b: ObservationBatch,
    clocks: dict[str, F64],
    lo: dict[str, float],
    df: F64,
    dx_orb: F64 | None = None,
    iono_k: float = 0.0,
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
        elif name.startswith("orb:") and dx_orb is not None:
            x[:, sl] = dx_orb[b.sat_ids.index(name[4:])]
        elif name == "iono_scale":
            x[:, sl.start] = iono_k
    return x


def _band(total_dof: F64, n: int, p: float = 0.95) -> tuple[F64, F64]:
    a = (1 - p) / 2
    lo: F64 = chi2.ppf(a, total_dof) / n
    hi: F64 = chi2.ppf(1 - a, total_dof) / n
    return lo, hi


def _integrity_metrics(
    err_enu: F64,
    hpl: F64,
    excluded: list[list[list[str]]],
    ti: NDArray[np.int64],
    fault_sats: dict[int, set[str]],
    est: Any,
    faults: list[dict[str, Any]],
    t_s: F64,
) -> dict[str, Any]:
    """FDE and protection-level statistics over all runs and epochs."""
    herr = np.hypot(err_enu[..., 0], err_enu[..., 1])  # (runs, n_ep)
    faulty = np.array([int(k) in fault_sats for k in ti])
    det = []
    false_ex = []
    first_det: list[float] = []
    for run_ex in excluded:
        hit = None
        for j, k in enumerate(ti):
            ex = set(run_ex[j])
            if faulty[j]:
                ok_j = fault_sats[int(k)] <= ex
                det.append(ok_j)
                if ok_j and hit is None:
                    hit = float(t_s[j] - t_s[np.argmax(faulty)])
            else:
                false_ex.append(bool(ex))
        if faulty.any():
            first_det.append(hit if hit is not None else math.nan)
    ok = np.isfinite(hpl)
    mi = (herr > hpl) & ok
    out: dict[str, Any] = {
        "fde_p_fa": est.fde_p_fa,
        "pl_p_md": est.pl_p_md,
        "pl_p_ff": est.pl_p_ff,
        "faults": faults,
        "fault_epochs_per_run": int(faulty.sum()),
        "detection_and_exclusion_rate": float(np.mean(det)) if det else None,
        "runs_with_fault_detected": float(np.mean(np.isfinite(first_det))) if first_det else None,
        "first_detection_delay_s_median": float(np.nanmedian(first_det))
        if first_det and np.isfinite(first_det).any()
        else None,
        "false_exclusion_rate_fault_free_epochs": float(np.mean(false_ex)) if false_ex else None,
        "hpl_m": {
            "median": float(np.median(hpl[ok])) if ok.any() else None,
            "p95": float(np.percentile(hpl[ok], 95)) if ok.any() else None,
            "final_median": float(np.nanmedian(hpl[:, -1])),
        },
        "misleading_information_rate": float(mi.sum()) / max(int(ok.sum()), 1),
        "misleading_information_rate_fault_epochs": float(mi[:, faulty].sum())
        / max(int(ok[:, faulty].sum()), 1)
        if faulty.any()
        else None,
        "hpl_over_error_median": float(np.median(hpl[ok] / np.maximum(herr[ok], 1e-9))) if ok.any() else None,
    }
    return out


def _fault_window_peak(err_enu: F64, t: F64, faults: Any, after_s: float = 1800.0) -> dict[str, float]:
    """Per-run peak horizontal error from each fault's start to ``after_s`` past its end."""
    m = np.zeros(t.size, dtype=bool)
    for fc in faults:
        m |= (t >= fc.start_s) & (t <= fc.start_s + fc.duration_s + after_s)
    peak = np.hypot(err_enu[:, m, 0], err_enu[:, m, 1]).max(axis=1)
    return summarize(peak)


def _spoof_deltas(
    cfg: ScenarioConfig, b: ObservationBatch, row_group: Any, sp: F64, sv: F64, site: F64, rot: F64
) -> F64:
    """Observable changes when a group's signals are those of a false, dragged-away receiver."""
    out = np.zeros(len(b))
    for g in cfg.groups:
        if g.spoof is None:
            continue
        sc = g.spoof
        m = (row_group == g.name) & (b.t_s >= sc.start_s)
        if not m.any():
            continue
        az = math.radians(sc.azimuth_deg)
        u_enu = np.array([math.sin(az), math.cos(az), 0.0])
        u_ecef = rot.T @ u_enu
        dt = b.t_s[m] - sc.start_s
        r_f = site + (sc.drag_mps * dt)[:, None] * u_ecef
        v_f = sc.drag_mps * u_ecef
        d_t = sp[m] - site
        d_f = sp[m] - r_f
        rho_t, rho_f = np.linalg.norm(d_t, axis=1), np.linalg.norm(d_f, axis=1)
        rr_t = np.einsum("ij,ij->i", d_t / rho_t[:, None], sv[m])
        rr_f = np.einsum("ij,ij->i", d_f / rho_f[:, None], sv[m] - v_f)
        k = b.kind[m]
        dv = np.zeros(int(m.sum()))
        dv[k == K_PR] = (rho_f - rho_t)[k == K_PR]
        dv[k == K_PRR] = (rr_f - rr_t)[k == K_PRR]
        dop = k == K_DOP
        dv[dop] = -(b.carrier_hz[m][dop] / C) * (rr_f - rr_t)[dop]
        out[m] = dv
    return out


def _gm(rng: np.random.Generator, n: int, dt: float, sigma: float, tau: float) -> F64:
    a = math.exp(-dt / tau)
    e = np.empty(n)
    e[0] = rng.normal(0.0, sigma)
    w = rng.normal(0.0, sigma * math.sqrt(1 - a * a), n)
    for k in range(1, n):
        e[k] = a * e[k - 1] + w[k]
    return e


def _aux_observations(
    cfg: ScenarioConfig,
    lay: StateLayout,
    loose_fix: dict[str, NDArray[np.int64]],
    site: F64,
    rot: F64,
    t_ep: F64,
    rng: np.random.Generator,
) -> dict[int, list[tuple[F64, F64, F64, str | None]]]:
    """Loose GNSS position fixes (ENU components) and barometric heights, one truth draw per run."""
    out: dict[int, list[tuple[F64, F64, F64, str | None]]] = {}
    n = len(t_ep)
    dt = float(t_ep[1] - t_ep[0]) if n > 1 else 1.0
    h_pos = np.zeros((3, lay.size))
    h_pos[:, lay["pos"]] = rot
    z_site = rot @ site
    for g in cfg.groups:
        if g.name not in loose_fix:
            continue
        err = np.stack(
            [
                _gm(rng, n, dt, s, g.loose_tau_s)
                for s in (g.loose_sigma_h_m, g.loose_sigma_h_m, g.loose_sigma_v_m)
            ],
            axis=1,
        )
        r = np.array([g.loose_sigma_h_m, g.loose_sigma_h_m, g.loose_sigma_v_m]) ** 2
        for k in loose_fix[g.name]:
            z = z_site + err[k]
            if g.spoof is not None and t_ep[k] >= g.spoof.start_s:
                az = math.radians(g.spoof.azimuth_deg)
                z = z + g.spoof.drag_mps * (t_ep[k] - g.spoof.start_s) * np.array(
                    [math.sin(az), math.cos(az), 0.0]
                )
            out.setdefault(int(k), []).append((h_pos, z, r, g.frontend))
    est = cfg.estimator
    if est.baro_sigma_m is not None:
        bias = _gm(rng, n, dt, est.baro_bias_sigma_m, est.baro_bias_tau_s)
        white = rng.normal(0.0, est.baro_sigma_m, n)
        r_b = np.array([est.baro_sigma_m**2 + est.baro_bias_sigma_m**2])
        for k in range(n):
            out.setdefault(k, []).append((h_pos[2:3], np.array([z_site[2] + bias[k] + white[k]]), r_b, None))
    return out


def _gnss_leo_metrics(cfg: ScenarioConfig, ee: F64, se: F64, t: F64, alarm_t: F64) -> dict[str, Any]:
    """Error over time, per-window errors (outage / spoofing) and consistency-alarm statistics."""
    hh = np.hypot(ee[..., 0], ee[..., 1])
    vv = np.abs(ee[..., 2])
    sig_h = np.hypot(se[..., 0], se[..., 1])
    q = [50, 95]
    step = max(1, len(t) // 400)
    out: dict[str, Any] = {
        "series": {
            "t_s": t[::step].tolist(),
            "h_err_p50_m": np.percentile(hh, 50, axis=0)[::step].tolist(),
            "h_err_p95_m": np.percentile(hh, 95, axis=0)[::step].tolist(),
            "v_err_p50_m": np.percentile(vv, 50, axis=0)[::step].tolist(),
            "h_sigma_mean_m": sig_h.mean(axis=0)[::step].tolist(),
        },
        "h_err_all_epochs_after_600s_m": summarize(hh[:, t >= 600.0].ravel()) if np.any(t >= 600.0) else None,
        "v_err_all_epochs_after_600s_m": summarize(vv[:, t >= 600.0].ravel()) if np.any(t >= 600.0) else None,
        "h_err_percentiles_all_epochs_after_600s_m": {
            str(p): float(np.percentile(hh[:, t >= 600.0], p)) for p in q
        }
        if np.any(t >= 600.0)
        else None,
    }
    windows: dict[str, Any] = {}
    spoof_start = None
    for g in cfg.groups:
        for i, o in enumerate(g.outages):
            w = (t >= o.start_s) & (t < o.start_s + o.duration_s)
            windows[f"{g.name}_outage{i}"] = {
                "start_s": o.start_s,
                "duration_s": o.duration_s,
                "epochs_with_update": int(w.sum()),
                "h_err_m": summarize(hh[:, w].ravel()) if w.any() else None,
                "h_err_at_end_m": summarize(hh[:, np.flatnonzero(w)[-1]]) if w.any() else None,
            }
        if g.spoof is not None:
            spoof_start = g.spoof.start_s
            w = t >= g.spoof.start_s
            windows[f"{g.name}_spoofed"] = {
                **g.spoof.model_dump(),
                "h_err_m": summarize(hh[:, w].ravel()) if w.any() else None,
                "h_err_final_m": summarize(hh[:, -1]),
            }
    out["windows"] = windows
    if cfg.estimator.consistency_frontend is not None:
        fin = np.isfinite(alarm_t)
        al: dict[str, Any] = {
            "frontend": cfg.estimator.consistency_frontend,
            "window_epochs": cfg.estimator.consistency_window,
            "p_fa_per_test": cfg.estimator.consistency_p_fa,
            "runs_with_alarm": float(fin.mean()),
        }
        if spoof_start is not None:
            early = fin & (alarm_t < spoof_start)
            det = fin & (alarm_t >= spoof_start)
            al["runs_alarm_before_spoofing_started"] = float(early.mean())
            al["detection_rate"] = float(det.mean())
            al["time_to_alarm_s"] = summarize(alarm_t[det] - spoof_start) if det.any() else None
        else:
            al["false_alarm_runs"] = float(fin.mean())
        out["consistency_alarm"] = al
    return out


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
    row_group = np.array([b0.constellations[j] for j in b0.sat]) if len(b0) else np.array([], dtype=str)
    drop = np.zeros(len(b0), dtype=bool)
    for g in cfg.groups:
        for o in g.outages:
            drop |= (row_group == g.name) & (b0.t_s >= o.start_s) & (b0.t_s < o.start_s + o.duration_s)
    if drop.any():
        b0 = b0.select(~drop)
        row_group = row_group[~drop]
    # loose coupling: fix epochs of each loose group, then drop its rows
    loose_fix: dict[str, NDArray[np.int64]] = {}
    for g in cfg.groups:
        if not g.loose:
            continue
        mg = row_group == g.name
        ks = [
            int(k)
            for k in np.unique(b0.t_idx[mg])
            if np.unique(b0.sat[mg & (b0.t_idx == k)]).size >= g.loose_min_sats
        ]
        loose_fix[g.name] = np.array(ks, dtype=np.int64)
        b0 = b0.select(~mg)
        row_group = row_group[~mg]
    rot = ecef_to_enu_matrix(site.lat_rad, site.lon_rad)
    ep_idx = np.unique(b0.t_idx)
    for fix_k in loose_fix.values():
        ep_idx = np.union1d(ep_idx, fix_k)
    if est.baro_sigma_m is not None:
        ep_idx = np.arange(len(t_ep))
    sp, sv = gather(geom.sat_pos, b0), gather(geom.sat_vel, b0)
    te = cfg.truth_errors
    orb_model = TleAgeErrorModel(te.sigma_r_m, te.sigma_i0_m, te.sigma_c_m, te.in_track_growth_m_per_day)
    im = te.iono_model
    iono_model = IonoModel(
        im.vtec_night_tecu, im.vtec_day_tecu, im.peak_local_hour, leo_fraction=im.leo_fraction
    )
    tle_cons = {g.name for g in cfg.groups if g.tle_file or g.tle_group}
    n_sat = mean_motions(b0, sp, sv)
    n_arr = np.array([n_sat.get(sid, 1.05e-3) for sid in b0.sat_ids])
    tle_idx = [j for j, c in enumerate(b0.constellations) if c in tle_cons]
    with_truth_errors = te.orbit_error or te.iono

    df_cons = {g.name for g in cfg.groups if g.sat_freq_offset_sigma > 0}
    lay = ekf_layout(b0, df_cons, tle_cons if est.orbit_states else None, est.iono_scale_state)
    ekf_cfg = EKFConfig(
        motion=est.motion,
        oscillator=osc,
        q_sat=est.sat_freq_rw_psd,
        init_pos_sigma_m=est.init_horizontal_sigma_m,
        init_drift_sigma_mps=C * osc.initial_offset_sigma,
        init_bias_sigma_m=C * est.init_clock_bias_sigma_s,
        gate_p=est.nis_gate_p,
        orbit_model=orb_model,
        tle_age_days=te.tle_age_days,
        iono=iono_model if est.iono_correction else None,
        iono_scale_sigma=te.iono_scale_sigma,
        iono_scale_tau_s=1e9,
        fde_p_fa=est.fde_p_fa,
        fde_max_exclusions=est.fde_max_exclusions,
        pl_p_md=est.pl_p_md,
        pl_p_ff=est.pl_p_ff,
        consistency_frontend=est.consistency_frontend,
        consistency_window=est.consistency_window,
        consistency_p_fa=est.consistency_p_fa,
    )
    utc0_h = b0.start.sod / 3600.0
    sig_df = {g.name: g.sat_freq_offset_sigma for g in cfg.groups}
    p0 = EKF(lay, ekf_cfg, np.zeros(lay.size), n_sat=n_sat).initial_covariance()
    for name, sl in lay.blocks.items():
        if name.startswith("df:"):
            sid = name.split(":", 1)[1]
            p0[sl, sl] = (C * sig_df[b0.constellations[b0.sat_ids.index(sid)]]) ** 2
    est_idx = np.array([i for i in range(lay.size) if not (lay["vel"].start <= i < lay["vel"].stop)])
    pos_idx = np.arange(lay["pos"].start, lay["pos"].stop)
    chol_p0 = np.linalg.cholesky(p0 + 1e-12 * np.eye(lay.size))
    fes = sorted({g.frontend for g in cfg.groups})
    rows_fe = {fe: b0.frontend == b0.frontends.index(fe) for fe in fes if fe in b0.frontends}

    bl = static_layout(b0, estimate_sat_freq=bool(df_cons))
    b_opts = StaticOptions(
        estimate_sat_freq=bool(df_cons),
        sat_freq_prior_sigma=max([g.sat_freq_offset_sigma for g in cfg.groups] + [1e-12]),
    )

    n_runs = runs or cfg.monte_carlo.runs
    n_ep = int(ep_idx.size)
    out_nees: list[F64] = []
    out_nees_s: list[F64] = []
    out_nees_pos: list[F64] = []
    block_nees: dict[str, list[float]] = {}
    groups_idx = {
        g: np.concatenate(
            [np.arange(sl.start, sl.stop) for n, sl in lay.blocks.items() if n.split(":")[0] == g]
        )
        for g in sorted({n.split(":")[0] for n in lay.blocks if n != "vel"})
    }
    out_nis: list[F64] = []
    out_dof: list[F64] = []
    e_ekf: list[F64] = []
    s_ekf: list[F64] = []
    e_rts: list[F64] = []
    s_rts: list[F64] = []
    e_bat: list[F64] = []
    chi_b: list[float] = []
    rej: list[int] = []
    fde_on = est.fde_p_fa > 0.0
    ti_all = ep_idx
    fault_rows = np.zeros(len(b0), dtype=bool)
    fault_sat_by_ep: dict[int, set[str]] = {}
    for fc in te.faults:
        if fc.sat_id not in b0.sat_ids:
            raise ValueError(f"fault satellite {fc.sat_id!r} has no observations in this scenario")
        m = (
            (b0.sat == b0.sat_ids.index(fc.sat_id))
            & (b0.kind == K_DOP)
            & (b0.t_s >= fc.start_s)
            & (b0.t_s < fc.start_s + fc.duration_s)
        )
        fault_rows |= m
        for k in np.unique(b0.t_idx[m]):
            fault_sat_by_ep.setdefault(int(k), set()).add(fc.sat_id)
    hpl_runs: list[F64] = []
    excl_runs: list[list[list[str]]] = []
    alarm_t: list[float] = []
    gm_groups = [g for g in cfg.groups if g.pr_gm_sigma_m > 0]
    spoof_delta = _spoof_deltas(cfg, b0, row_group, sp, sv, site_ecef, rot)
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
        dx_orb = None
        iono_k = 0.0
        if with_truth_errors:
            sp_t, sv_t = sp, sv
            if te.orbit_error:
                dx0 = np.zeros((len(b0.sat_ids), 6))
                for j in tle_idx:
                    dx0[j] = rng.multivariate_normal(
                        np.zeros(6), orb_model.prior_cov(float(n_arr[j]), te.tle_age_days)
                    )
                dx_orb = propagate_errors(dx0, n_arr, t_ep)
                sp_t, sv_t = apply_error(sp, sv, dx_orb[b0.sat, b0.t_idx])
            val = observables(b0, sp_t, sv_t, site_ecef, lo, df)
            if te.iono:
                iono_k = float(rng.normal(0.0, te.iono_scale_sigma))
                val += (1.0 + iono_k) * iono_terms(b0, sp_t, sv_t, site_ecef, iono_model)
        else:
            val = b0.value.copy()
        for fe, m in rows_fe.items():
            y = clocks[fe][b0.t_idx, 1]
            dop = m & (b0.kind == K_DOP)
            val[dop] += -(b0.carrier_hz[dop] / C) * C * y[dop]
            prr = m & (b0.kind == K_PRR)
            val[prr] += C * y[prr]
            pr = m & (b0.kind == K_PR)
            val[pr] += C * clocks[fe][b0.t_idx[pr], 0]
        for fc in te.faults:
            m = fault_rows & (b0.sat == b0.sat_ids.index(fc.sat_id))
            val[m] += fc.bias_hz + fc.ramp_hz_s * (b0.t_s[m] - fc.start_s)
        for g in gm_groups:
            a = math.exp(-float(np.diff(t_ep[:2])[0]) / g.pr_gm_tau_s) if len(t_ep) > 1 else 0.0
            pr_g = (row_group == g.name) & (b0.kind == K_PR)
            for j in np.unique(b0.sat[pr_g]):
                e = np.empty(len(t_ep))
                e[0] = rng.normal(0.0, g.pr_gm_sigma_m)
                w = rng.normal(0.0, g.pr_gm_sigma_m * math.sqrt(1 - a * a), len(t_ep))
                for k in range(1, len(t_ep)):
                    e[k] = a * e[k - 1] + w[k]
                m = pr_g & (b0.sat == j)
                val[m] += e[b0.t_idx[m]]
        val += spoof_delta
        noisy = b0.with_values(val + rng.normal(size=val.size) * b0.sigma)
        xt = _truth_matrix(lay, site_ecef, b0, clocks, lo, df, dx_orb, iono_k)
        x0 = xt[0] + chol_p0 @ rng.normal(size=lay.size)  # full P0 (orbit blocks are correlated)
        x0[lay["vel"]] = 0.0
        f = EKF(lay, ekf_cfg, x0, p0.copy(), n_sat=n_sat, utc0_h=utc0_h, enu_rot=rot)
        f.t = float(t_ep[0])  # the prior and the truth draw refer to the scenario start
        aux = _aux_observations(cfg, lay, loose_fix, site_ecef, rot, t_ep, rng)
        res = f.run(noisy, sp, sv, aux=aux)
        ti = ep_idx
        _, xs, ps = res.arrays()
        xr, pr_s = rts_smooth(res)
        xt_e = xt[ti]
        ix = np.ix_(est_idx, est_idx)
        for xx, pp, store in ((xs, ps, out_nees), (xr, pr_s, out_nees_s)):
            e = (xx - xt_e)[:, est_idx]
            store.append(np.einsum("ki,ki->k", e, np.linalg.solve(pp[:, ix[0], ix[1]], e[..., None])[..., 0]))
        for grp, gi in groups_idx.items():
            eg = (xs[-1] - xt_e[-1])[gi]
            block_nees.setdefault(grp, []).append(
                float(eg @ np.linalg.solve(ps[-1][np.ix_(gi, gi)], eg)) / gi.size
            )
        ep = (xs - xt_e)[:, pos_idx]
        pp_pos = ps[:, pos_idx[0] : pos_idx[-1] + 1, pos_idx[0] : pos_idx[-1] + 1]
        out_nees_pos.append(np.einsum("ki,ki->k", ep, np.linalg.solve(pp_pos, ep[..., None])[..., 0]))
        out_nis.append(np.array(res.history.nis))
        out_dof.append(np.array(res.history.n_used, dtype=np.float64))
        rej.append(int(sum(res.history.n_rejected)))
        if fde_on:
            hpl_runs.append(np.array(res.history.hpl_m))
            excl_runs.append(res.history.excluded)
        alarm_t.append(f.alarm_t if f.alarm_t is not None else math.nan)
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
    t = t_ep[ep_idx]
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
            "ekf_position_only_time_avg_over_3": float(np.array(out_nees_pos).mean() / 3.0),
            "ekf_position_only_final_avg_over_3": float(np.array(out_nees_pos)[:, -1].mean() / 3.0),
            "ekf_final_by_block_avg_over_dim": {k: float(np.mean(v)) for k, v in block_nees.items()},
        },
        "truth_errors": {"orbit_error": te.orbit_error, "iono": te.iono, "tle_age_days": te.tle_age_days},
        "filter_models": {
            "orbit_states": est.orbit_states,
            "iono_correction": est.iono_correction,
            "iono_scale_state": est.iono_scale_state,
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
        "integrity": _integrity_metrics(
            ee,
            np.array(hpl_runs),
            excl_runs,
            ti_all,
            fault_sat_by_ep,
            est,
            [f.model_dump() for f in te.faults],
            t_ep[ti_all],
        )
        if fde_on
        else None,
        "fault_window_peak_horizontal_error_m": _fault_window_peak(ee, t_ep[ti_all], te.faults)
        if te.faults
        else None,
        "batch_ls_mean_reduced_chi2": float(np.mean(chi_b)),
        "gnss_leo": _gnss_leo_metrics(cfg, ee, se, t, np.array(alarm_t)),
        "notes": "batch LS models a constant drift per front end; the truth oscillator is a random walk",
    }
    return EKFMCResult(metrics, t, nees_e, nees_s, nis, dof, ee, se, er, sr, eb, nd)
