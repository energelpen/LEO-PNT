"""Week 6: RIC/CW orbit error, TLE-age prior, ionosphere model, EKF v2 Jacobians and consistency."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leo_pnt.channel.ionosphere import IonoModel
from leo_pnt.core.frames import geodetic_to_ecef
from leo_pnt.estimation.ekf import EKF, EKFConfig, ekf_layout, mean_motions
from leo_pnt.estimation.models import gather
from leo_pnt.orbits.orbit_error import TleAgeErrorModel, apply_error, cw_stm, propagate_errors, ric_basis
from leo_pnt.sim.ekf_runner import iono_terms, observables, run_ekf_mc
from leo_pnt.sim.measurement_sim import ReceiverTruth, build_geometry
from leo_pnt.sim.scenario import build, load_scenario

ROOT = Path(__file__).resolve().parents[1]
N = 1.05e-3


def test_ric_basis_orthonormal(orbcomm_tles) -> None:  # type: ignore[no-untyped-def]
    r = np.array([7.0e6, 1.0e5, 2.0e5])
    v = np.array([0.0, 4.0e3, 6.0e3])
    q, n = ric_basis(r, v)
    assert np.allclose(q.T @ q, np.eye(3), atol=1e-12)
    assert np.allclose(q[:, 0], r / np.linalg.norm(r))
    assert 0.0 < n < 2e-3


def test_cw_stm_composition_and_bounded_motion() -> None:
    a, b = 300.0, 700.0
    assert np.allclose(cw_stm(N, a + b), cw_stm(N, b) @ cw_stm(N, a), atol=1e-9)
    x0 = np.array([100.0, 0.0, 0.0, 0.0, -2 * N * 100.0, 0.0])  # yd = -2 n x: no secular drift
    period = 2 * np.pi / N
    assert np.allclose(cw_stm(N, period) @ x0, x0, atol=1e-6)


def test_tle_age_prior_secular_drift_matches_growth() -> None:
    m = TleAgeErrorModel()
    p = m.prior_cov(N, 2.0)
    assert np.allclose(p, p.T) and np.all(np.linalg.eigvalsh(p) > 0)
    # in-track position sigma after one day: secular part grows by in_track_growth per day
    t = 86400.0
    phi = cw_stm(N, t)
    s_y = np.sqrt((phi @ p @ phi.T)[1, 1])
    assert s_y > m.sigma_i0_m + 2.0 * m.in_track_growth_m_per_day


def test_iono_magnitudes_and_scaling() -> None:
    im = IonoModel()
    r_rx = geodetic_to_ecef(np.radians(51.48), 0.0, 46.0)
    up = r_rx / np.linalg.norm(r_rx)
    r_sat = r_rx + up * 750e3
    stec = im.stec_tecu(r_sat[None], r_rx[None], np.array([14.0]), 0.0)
    assert stec[0] == pytest.approx(im.leo_fraction * im.vtec_day_tecu, rel=1e-6)  # zenith at the peak hour
    d137, _ = im.delay_and_rate(
        r_sat[None], np.zeros((1, 3)), r_rx[None], np.array([14.0]), 0.0, np.array([137.5e6])
    )
    d1575, _ = im.delay_and_rate(
        r_sat[None], np.zeros((1, 3)), r_rx[None], np.array([14.0]), 0.0, np.array([1575.42e6])
    )
    assert d137[0] / d1575[0] == pytest.approx((1575.42 / 137.5) ** 2, rel=1e-9)
    assert im.mapping(np.array([np.pi / 2]))[0] == pytest.approx(1.0)


def _tight_geometry():  # type: ignore[no-untyped-def]
    cfg = load_scenario(ROOT / "configs/scenarios/ekf_gnss_orbcomm_tight.yaml").model_copy(
        update={"duration_s": 600}
    )
    grid, groups, site, _ = build(cfg, ROOT)
    pos = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    df = np.zeros(sum(len(g.ephemeris.sat_ids) for g in groups))
    geom = build_geometry(groups, grid, ReceiverTruth.static(pos, len(grid), 0.0, 0.0, grid.offsets_s()), df)
    return geom, pos, df


def test_observables_reproduce_geometry_and_iono_sign() -> None:
    geom, pos, df = _tight_geometry()
    b = geom.batch
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    assert np.max(np.abs(observables(b, sp, sv, pos, {}, df) - b.value)) < 1e-6
    it = iono_terms(b, sp, sv, pos, IonoModel())
    pr = b.kind == 3
    assert np.all(it[pr] > 0)  # code delayed


def test_orbit_and_iono_jacobians_match_finite_differences() -> None:
    geom, pos, _ = _tight_geometry()
    b = geom.batch
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = ekf_layout(b, set(), {"orbcomm"}, True)
    x = np.zeros(lay.size)
    x[lay["pos"]] = pos
    f = EKF(lay, EKFConfig(iono=IonoModel()), x, n_sat=mean_motions(b, sp, sv), utc0_h=b.start.sod / 3600)
    f.x[lay["iono_scale"]] = 0.1
    key = next(n for n in lay.names() if n.startswith("orb:"))
    f.x[lay[key]] = [50.0, -300.0, 80.0, 0.05, -0.1, 0.02]
    h, big_h = f.measurement(b, sp, sv)
    sl = lay[key]
    rows = np.abs(big_h[:, sl]).sum(axis=1) > 0
    assert rows.any()
    for i, st in enumerate([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3]):
        f.x[sl.start + i] += st
        h2, _ = f.measurement(b, sp, sv)
        f.x[sl.start + i] -= st
        col = big_h[rows, sl.start + i]
        assert np.max(np.abs((h2 - h)[rows] / st - col)) < 0.01 * np.max(np.abs(col))
    k = lay["iono_scale"].start
    f.x[k] += 1e-3
    h2, _ = f.measurement(b, sp, sv)
    assert np.allclose((h2 - h) / 1e-3, big_h[:, k], atol=1e-5)


def test_apply_error_matches_time_shift_for_pure_in_track_offset() -> None:
    geom, _, _ = _tight_geometry()
    r, v = geom.sat_pos[0], geom.sat_vel[0]
    dx = np.zeros((r.shape[0], 6))
    dx[:, 1] = 100.0
    rt, _ = apply_error(r, v, dx)
    q, _ = ric_basis(r, v)
    assert np.allclose(np.einsum("kij,ki->kj", q, rt - r), [0.0, 100.0, 0.0], atol=1e-6)
    out = propagate_errors(dx[:1], np.array([N]), np.array([0.0, 10.0]))
    assert out.shape == (1, 2, 6)


def test_ekf_v2_consistent_with_orbit_and_iono_truth() -> None:
    cfg = load_scenario(ROOT / "configs/scenarios/ekf_v2_ablation_d.yaml").model_copy(
        update={"duration_s": 7200.0}
    )
    m = run_ekf_mc(cfg, ROOT, runs=12).metrics
    blocks = m["nees"]["ekf_final_by_block_avg_over_dim"]
    assert 0.6 < m["nees"]["ekf_time_avg_over_dof"] < 1.4
    assert 0.5 < blocks["pos"] < 1.8
    assert 0.9 < m["nis"]["total_over_dof"] < 1.1
