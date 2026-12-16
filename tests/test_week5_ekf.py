"""Week 5: EKF v1, NIS gating, RTS smoother, NEES/NIS Monte Carlo consistency."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from leo_pnt.core.constants import C
from leo_pnt.core.frames import geodetic_to_ecef
from leo_pnt.estimation.batch_ls import StaticOptions, solve_static
from leo_pnt.estimation.ekf import EKF, EKFConfig, ekf_layout, rts_smooth
from leo_pnt.estimation.models import gather, static_layout
from leo_pnt.sim.clocks import TCXO, OscillatorProfile
from leo_pnt.sim.ekf_runner import run_ekf_mc
from leo_pnt.sim.measurement_sim import ReceiverTruth, add_noise, build_geometry
from leo_pnt.sim.scenario import build, load_scenario

ROOT = Path(__file__).resolve().parents[1]
PERFECT = OscillatorProfile("perfect", 0.0, 0.0, 0.5e-6, "test")


def _tight(duration: float = 900.0, rate: float = 0.2, **est: object):  # type: ignore[no-untyped-def]
    cfg = load_scenario(ROOT / "configs/scenarios/ekf_gnss_orbcomm_tight.yaml")
    e = cfg.estimator.model_copy(update=est)
    return cfg.model_copy(update={"duration_s": duration, "rate_hz": rate, "estimator": e})


def _geometry(drift: float = 2e-7, bias: float = 1e-5):  # type: ignore[no-untyped-def]
    cfg = _tight()
    grid, groups, site, _ = build(cfg, ROOT)
    pos = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    rx = ReceiverTruth.static(pos, len(grid), drift, bias, grid.offsets_s())
    geom = build_geometry(groups, grid, rx)
    return geom, pos


def test_clock_process_noise_matches_oscillator_model() -> None:
    geom, _pos = _geometry()
    lay = ekf_layout(geom.batch, set())
    f = EKF(lay, EKFConfig(oscillator=TCXO), np.zeros(lay.size))
    fm, q = f.transition(7.0)
    d, b = lay["drift:gnss0"].start, lay["bias:gnss0:GPS"].start
    q_ref = C**2 * TCXO.q_matrix(7.0)  # [bias, drift] in m, m/s
    assert q[b, b] == pytest.approx(q_ref[0, 0], rel=1e-12)
    assert q[d, d] == pytest.approx(q_ref[1, 1], rel=1e-12)
    assert q[b, d] == pytest.approx(q_ref[0, 1], rel=1e-12)
    assert fm[b, d] == 7.0


def test_ekf_matches_batch_without_process_noise() -> None:
    """No process noise and a constant clock: the EKF's final state equals the batch LS solution."""
    geom, pos = _geometry()
    rng = np.random.default_rng(3)
    b = add_noise(geom, rng)
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = ekf_layout(b, set())
    cfg = EKFConfig(oscillator=PERFECT, q_pos_static=0.0, init_pos_sigma_m=1e4, init_bias_sigma_m=1e6)
    x0 = np.zeros(lay.size)
    x0[lay["pos"]] = pos + np.array([300.0, -200.0, 100.0])
    res = EKF(lay, cfg, x0).run(b, sp, sv)
    blay = static_layout(b)
    bres = solve_static(b, sp, sv, x0[lay["pos"]], StaticOptions(), layout=blay)
    sig = np.sqrt(np.diag(res.P[lay["pos"], lay["pos"]]))
    assert np.all(np.abs(res.x[lay["pos"]] - bres.pos_ecef) < 0.2 * sig)
    assert np.allclose(np.sqrt(np.diag(bres.pos_cov)), sig, rtol=0.1)


def test_rts_static_no_noise_smooths_to_final_estimate() -> None:
    geom, pos = _geometry()
    b = add_noise(geom, np.random.default_rng(4))
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = ekf_layout(b, set())
    cfg = EKFConfig(oscillator=PERFECT, q_pos_static=0.0)
    x0 = np.zeros(lay.size)
    x0[lay["pos"]] = pos + 50.0
    res = EKF(lay, cfg, x0).run(b, sp, sv)
    xs, ps = rts_smooth(res)
    p = lay["pos"]
    assert np.allclose(xs[0, p], res.x[p], atol=1e-3)
    assert np.allclose(ps[0][p, p], res.P[p, p], rtol=1e-3, atol=1e-6)
    for pk in ps[:: max(1, len(ps) // 10)]:
        assert np.allclose(pk, pk.T) and np.all(np.linalg.eigvalsh(pk) > 0)


def test_nis_gate_rejects_outlier() -> None:
    geom, pos = _geometry()
    b = add_noise(geom, np.random.default_rng(5))
    k = int(np.flatnonzero(b.t_idx == b.t_idx[len(b) // 2])[0])
    v = b.value.copy()
    v[k] += 200.0 * b.sigma[k]
    bad = b.with_values(v)
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = ekf_layout(b, set())
    x0 = np.zeros(lay.size)
    x0[lay["pos"]] = pos + 30.0
    res = EKF(lay, EKFConfig(oscillator=TCXO, gate_p=0.999), x0).run(bad, sp, sv)
    assert sum(res.history.n_rejected) >= 1
    assert np.linalg.norm(res.x[lay["pos"]] - pos) < 5.0


def test_monte_carlo_nees_nis_consistent() -> None:
    cfg = _tight(duration=1200.0, rate=0.1)
    res = run_ekf_mc(cfg, ROOT, runs=25)
    m = res.metrics
    assert 0.8 < m["nees"]["ekf_time_avg_over_dof"] < 1.25
    assert m["nees"]["ekf_fraction_epochs_in_band"] > 0.85
    assert 0.9 < m["nis"]["total_over_dof"] < 1.1
    assert res.nees_ekf.shape == (25, res.t_s.size)
    assert math.isfinite(m["final_horizontal_error_m"]["rts"]["rms"])
