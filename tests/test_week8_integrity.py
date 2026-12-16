"""Week 8: Iridium burst parsing, RAIM / innovation FDE and protection levels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2, ncx2

from leo_pnt.dsp.frontends.iridium import (
    CHANNEL_SPACING_HZ,
    assign_channel,
    burst_observation,
    parse_raw,
    parse_raw_line,
    unix_to_timetag,
)
from leo_pnt.estimation.integrity import ekf_hpl, innovation_fde, noncentrality, wls_raim

ROOT = Path(__file__).resolve().parents[1]

# Constructed lines in the documented RAW format (not real captures). The trailing bit string
# stands in for demodulated content and must never survive parsing.
LINES = [
    "RAW: i-1765872000-t1 0000599.9997 1626270208 N:32.12-80.05 I:00000000000 100% 0.13551 179 0101",
    "RAW: i-1765872000-t1 0001234.5000 1622000000 A:OK I:00000000027 95% 0.00700 179 1100",
    "RAW: i-1765872000-t1 0002000.0000 1621000000 A:OK I:00000000028 40% 0.00100 50 1111",
    "some other output line",
]


def test_parser_keeps_only_time_frequency_quality() -> None:
    b = parse_raw_line(LINES[0])
    assert b is not None
    assert b.freq_hz == 1626270208 and b.confidence_pct == 100 and b.n_symbols == 179
    assert abs(b.t_unix_s - (1765872000 + 0.5999997)) < 1e-9
    assert not any("0101" in str(v) for v in vars(b).values())  # bits dropped
    assert parse_raw_line(LINES[3]) is None
    bursts = list(parse_raw(LINES, min_confidence=90))
    assert len(bursts) == 2  # low-confidence burst rejected
    assert unix_to_timetag(1765872000.0).iso().startswith("2025-12-16T08:00:00")


def test_channel_assignment_resolves_doppler_ambiguity() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        k = int(rng.integers(0, 240))
        true_dop = rng.uniform(-36e3, 36e3)
        f = 1616.0e6 + CHANNEL_SPACING_HZ / 2 + k * CHANNEL_SPACING_HZ + true_dop
        pred = true_dop + rng.normal(0, 3e3)  # TLE + oscillator prediction error
        kk, _, dop = assign_channel(f, pred)
        assert kk == k and abs(dop - true_dop) < 1e-3
    b = parse_raw_line(LINES[1])
    assert b is not None
    obs = burst_observation(b, "IRIDIUM 106", predicted_doppler_hz=0.0, sigma_hz=10.0)
    assert obs.constellation == "iridium" and abs(obs.value) < CHANNEL_SPACING_HZ / 2


def test_noncentrality_matches_definition() -> None:
    lam = noncentrality(3, 1e-3, 1e-3)
    t = chi2.ppf(1 - 1e-3, 3)
    assert abs(ncx2.cdf(t, 3, lam) - 1e-3) < 1e-8


def _geometry(n: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.normal(size=(n, 3))
    u[:, 2] = np.abs(u[:, 2])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.hstack([-u, np.ones((n, 1))])


def test_wls_raim_detects_and_excludes_fault() -> None:
    rng = np.random.default_rng(4)
    h = _geometry(9, rng)
    sig = np.full(9, 2.0)
    x_true = np.array([10.0, -5.0, 3.0, 100.0])
    y = h @ x_true + rng.normal(size=9) * sig
    clean = wls_raim(h, y, sig)
    assert clean.passed and not clean.excluded and np.isfinite(clean.hpl_m)
    y_bad = y.copy()
    y_bad[4] += 80.0
    r = wls_raim(h, y_bad, sig)
    assert r.excluded == [4] and r.passed
    assert np.linalg.norm(r.x[:2] - x_true[:2]) < 3 * clean.hpl_m


def test_raim_false_alarm_rate_and_hpl_bound() -> None:
    """Fault-free: alarm rate ~ P_fa; no epoch with horizontal error above the HPL."""
    rng = np.random.default_rng(5)
    alarms = 0
    over = 0
    n = 3000
    for _ in range(n):
        h = _geometry(8, rng)
        sig = np.full(8, 1.0)
        y = h @ np.zeros(4) + rng.normal(size=8) * sig
        r = wls_raim(h, y, sig, p_fa=0.05, max_exclusions=0)
        alarms += not r.passed
        over += float(np.hypot(r.x[0], r.x[1])) > r.hpl_m
    assert 0.03 < alarms / n < 0.07
    assert over == 0


def test_innovation_fde_groups_and_ekf_hpl() -> None:
    s = np.diag([1.0, 1.0, 1.0, 1.0])
    y = np.array([0.1, -0.2, 9.0, 8.5])  # rows 2 and 3 are the same satellite
    keep, nis, thr = innovation_fde(y, s, 1e-3, groups=np.array([0, 1, 2, 2]))
    assert keep.tolist() == [True, True, False, False] and nis <= thr
    keep1, _, _ = innovation_fde(np.array([12.0]), np.eye(1), 1e-3)
    assert not keep1[0]  # a lone faulty measurement is excluded (the prediction is the redundancy)
    p_en = np.diag([100.0**2, 50.0**2])
    k_en = np.array([[10.0, 1.0], [0.0, 5.0]])
    hpl = ekf_hpl(p_en, k_en, np.eye(2))
    assert hpl >= 5.32 * 100.0  # at least the fault-free bound K_ff * sigma_major (K_ff = 5.33)


def test_integrity_scenarios_load() -> None:
    from leo_pnt.sim.scenario import load_scenario

    sc = load_scenario(ROOT / "configs" / "scenarios" / "ekf_v2_om_fde_step.yaml")
    assert sc.estimator.fde_p_fa == pytest.approx(1e-3)
    assert sc.truth_errors.faults[0].sat_id == "ORBCOMM FM113"
    three = load_scenario(ROOT / "configs" / "scenarios" / "ekf_v2_three_const_2h.yaml")
    assert {g.name for g in three.groups} == {"orbcomm", "meteor_m23", "meteor_m24", "iridium"}
