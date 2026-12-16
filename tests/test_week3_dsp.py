"""Week 3: synthetic IQ, acquisition and Kalman carrier tracking against known truth."""

from __future__ import annotations

import numpy as np
import pytest

from leo_pnt.dsp.acquisition import acquire, doppler_window
from leo_pnt.dsp.tracking import KalmanCarrierTracker, TrackerConfig, pll_jitter_theory, squaring_loss_cn0
from leo_pnt.sim.iq_sim import IQGenerator, IQSpec, rrc_taps

FS = 19200.0
T_TRUTH = np.arange(0.0, 601.0)
FD_TRUTH = -3000.0 * np.tanh((T_TRUTH - 300.0) / 90.0)  # Orbcomm-like S-curve [Hz]


def _gen(mod: str, cn0: float, dur: float, seed: int = 1, **kw: float) -> IQGenerator:
    return IQGenerator(
        IQSpec(fs_hz=FS, duration_s=dur, cn0_dbhz=cn0, modulation=mod, seed=seed, **kw), T_TRUTH, FD_TRUTH
    )


def test_rrc_unit_energy_and_symmetry() -> None:
    h = rrc_taps(0.4, 4)
    assert np.sum(h**2) == pytest.approx(1.0)
    assert np.allclose(h, h[::-1])


def test_tone_phase_matches_truth() -> None:
    g = _gen("tone", 120.0, 2.0)
    t, x = g.all_samples()
    t = t + 0  # times start at the truth grid start
    ref = np.exp(2j * np.pi * g.phase_cycles(t))
    assert np.max(np.abs(np.angle(x * np.conj(ref)))) < 1e-3


def test_noise_level_sets_cn0() -> None:
    g = _gen("tone", 40.0, 5.0)
    t, x = g.all_samples()
    resid = x - np.exp(2j * np.pi * g.phase_cycles(t))
    n0 = np.mean(np.abs(resid) ** 2) / FS
    assert 10 * np.log10(1 / n0) == pytest.approx(40.0, abs=0.1)


def test_chunks_are_contiguous() -> None:
    g = _gen("sdpsk", 50.0, 2.5)
    ts = [t for t, _ in g.chunks(0.7)]
    t = np.concatenate(ts)
    assert t.size == int(2.5 * FS)
    assert np.allclose(np.diff(t), 1 / FS)


def test_psk_needs_integer_sps() -> None:
    g = IQGenerator(IQSpec(fs_hz=20000.0, duration_s=0.1, modulation="sdpsk"), T_TRUTH, FD_TRUTH)
    with pytest.raises(ValueError):
        g.all_samples()


def test_acquisition_tone_and_noise_only() -> None:
    g = _gen("tone", 40.0, 1.0)
    t, x = next(g.chunks(1.0, t_start=100.0))
    fp = float(g.freq_hz(np.array([t.mean()]))[0])
    fdot = float(g.spline(t.mean(), 1))
    a = acquire(x, FS, fp - 300, fp + 300, fdot_hz_s=fdot)
    assert a.detected and abs(a.freq_hz - fp) < 0.5
    rng = np.random.default_rng(3)
    noise = (rng.normal(size=x.size) + 1j * rng.normal(size=x.size)).astype(np.complex64)
    assert not acquire(noise, FS, fp - 300, fp + 300).detected


def test_acquisition_sdpsk_fourth_power() -> None:
    g = _gen("sdpsk", 55.0, 1.0)
    t, x = next(g.chunks(1.0, t_start=240.0))
    fp = float(g.freq_hz(np.array([t.mean()]))[0])
    fdot = float(g.spline(t.mean(), 1))
    a = acquire(x, FS, fp - 300, fp + 300, power=4, fdot_hz_s=fdot)
    assert a.detected and abs(a.freq_hz - fp) < 1.0


def test_doppler_window() -> None:
    lo, hi = doppler_window(np.array([-100.0, 50.0, 20.0]), 200.0)
    assert (lo, hi) == (-300.0, 250.0)


def _track(mod: str, cn0: float, power: int, dur: float = 40.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = _gen(mod, cn0, dur)
    it = g.chunks(1.0, t_start=240.0)
    t, x = next(it)
    fdot = float(g.spline(t.mean(), 1))
    fp = float(g.freq_hz(np.array([t.mean()]))[0])
    a = acquire(x, FS, fp - 300, fp + 300, power=power, fdot_hz_s=fdot)
    trk = KalmanCarrierTracker(
        TrackerConfig(fs_hz=FS, power=power, cn0_init_dbhz=cn0), a.freq_hz - 0.5 * fdot, float(t[0]), fdot
    )
    trk.process(x)
    for _, x in it:
        trk.process(x)
    o = trk.out.arrays()
    err = o["freq_hz"] - g.freq_hz(o["t_s"])
    skip = 50  # 5 s convergence
    return err[skip:], o["sigma_freq_hz"][skip:], o["locked"][skip:]


@pytest.mark.parametrize(("mod", "cn0", "power"), [("tone", 40.0, 1), ("tone", 35.0, 1), ("sdpsk", 55.0, 4)])
def test_tracked_doppler_error_consistent_with_kf(mod: str, cn0: float, power: int) -> None:
    """Week 3 acceptance: tracked Doppler error is consistent with the filter's own covariance."""
    err, sig, locked = _track(mod, cn0, power)
    rms = float(np.sqrt(np.mean(err**2)))
    assert np.all(locked > 0.5)
    assert abs(np.mean(err)) < 0.5 * np.mean(sig) + 0.01
    assert 0.3 * np.mean(sig) < rms < 1.5 * np.mean(sig)


def test_theory_helpers() -> None:
    assert pll_jitter_theory(10.0, 40.0, 0.02) == pytest.approx(np.sqrt(10 / 1e4 * (1 + 1 / 400)))
    assert squaring_loss_cn0(80.0, 1, 19200.0) == pytest.approx(80.0, abs=0.01)
    # 4th-power loss grows quickly at low SNR
    assert squaring_loss_cn0(50.0, 4, 19200.0) < 50.0 - 10.0
