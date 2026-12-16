"""Week 3: SigMF I/O, synthetic source, capture scheduling and the Orbcomm front end."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import ObsKind, PassInfo
from leo_pnt.dsp.frontends.orbcomm import Decimator, OrbcommFrontendConfig, detect_channels, process_source
from leo_pnt.sdr.capture import SigMFSource, SyntheticSource, record
from leo_pnt.sdr.scheduler import format_jobs, plan_captures
from leo_pnt.sdr.sigmf_io import iter_sigmf, read_sigmf_info, verify_sha512, write_sigmf
from leo_pnt.sim.iq_sim import IQGenerator, IQSpec

FS = 307200.0
START = TimeTag.from_iso("2026-12-16T06:00:00Z", sigma_s=0.02)
T = np.arange(0.0, 601.0)


def _source(
    dur: float, offs: list[float], cn0s: list[float], seed: int = 0
) -> tuple[SyntheticSource, list[IQGenerator]]:
    gens = []
    for k, c in enumerate(cn0s):
        fd = -3000.0 * np.tanh((T - 300.0 - 60 * k) / 90.0)
        spec = IQSpec(fs_hz=FS, duration_s=dur, cn0_dbhz=c, modulation="sdpsk", seed=k + 1, add_noise=False)
        gens.append(IQGenerator(spec, T, fd))
    return SyntheticSource(gens, offs, 137.5e6, START, t0_s=240.0, seed=seed), gens


def test_sigmf_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = (rng.normal(size=5000) + 1j * rng.normal(size=5000)).astype(np.complex64)
    info = write_sigmf(
        tmp_path / "rec", [x[:1234], x[1234:]], 48e3, 137.5e6, START, hw="test", extra={"note": 1}
    )
    back = read_sigmf_info(tmp_path / "rec.sigmf-meta")
    assert back.n_samples == 5000 and back.sample_rate_hz == 48e3 and back.center_freq_hz == 137.5e6
    assert back.start is not None and abs(back.start.seconds_since(START)) < 1e-6
    assert back.start.sigma_s == pytest.approx(0.02)
    assert verify_sha512(back)
    y = np.concatenate([c for _, c in iter_sigmf(info.data_path, chunk_s=0.03)])
    assert np.array_equal(x, y)
    meta = json.loads(info.meta_path.read_text())
    assert meta["global"]["leo_pnt:note"] == 1 and meta["global"]["leo_pnt:receive_only"] is True


def test_sigmf_metadata_validates_with_sigmf_library(tmp_path: Path) -> None:
    sigmf = pytest.importorskip("sigmf")
    info = write_sigmf(tmp_path / "v", np.zeros(100, np.complex64), 48e3, 137.5e6, START)
    f = sigmf.sigmffile.fromfile(str(info.meta_path))
    f.validate()


def test_record_from_synthetic_source(tmp_path: Path) -> None:
    src, _ = _source(1.0, [10e3], [50.0])
    info = record(src, tmp_path / "syn", 1.0)
    assert info.n_samples == int(FS) and info.start is not None
    assert abs(info.start.seconds_since(START)) < 1e-6
    replay = SigMFSource(info.meta_path)
    assert replay.read(1000).size == 1000


def test_synthetic_source_needs_noise_free_generators() -> None:
    g = IQGenerator(IQSpec(fs_hz=FS, duration_s=1.0), T, 0 * T)
    with pytest.raises(ValueError):
        SyntheticSource([g], [0.0], 137.5e6, START)


def test_decimator_tone_frequency_and_delay() -> None:
    fs_in, f = FS, 12345.0
    d = Decimator(fs_in, 12000.0, 19200.0, 5e3)
    n = np.arange(int(fs_in))
    x = np.exp(2j * np.pi * f * n / fs_in)
    y = np.concatenate([d(x[:100000]), d(x[100000:])])  # stateful across calls
    assert y.size == int(fs_in) // 16
    ph = np.unwrap(np.angle(y[200:]))
    f_meas = np.polyfit(np.arange(ph.size) / 19200.0, ph, 1)[0] / (2 * np.pi)
    assert f_meas == pytest.approx(345.0, abs=1e-6)
    assert abs(np.mean(np.abs(y[200:])) - 1.0) < 0.01  # passband gain


def test_detect_channels() -> None:
    src, _ = _source(2.0, [40e3, -70e3], [50.0, 46.0])
    x = src.read(int(2 * FS))
    found = detect_channels(x, FS, OrbcommFrontendConfig())
    assert len(found) == 2
    assert abs(found[0] + 70e3) < 3e3 and abs(found[1] - 40e3) < 3e3


def test_frontend_end_to_end_doppler_vs_truth() -> None:
    """Synthetic SDPSK -> detect -> channelise -> 4th-power acquire -> track -> Observations."""
    offs = [40e3, -70e3]
    src, gens = _source(40.0, offs, [50.0, 46.0])
    res = process_source(src, 40.0)
    assert len(res) == 2
    for r in res:
        k = int(np.argmin([abs(o - r.offset_hz) for o in offs]))
        assert r.tracker is not None
        o = r.tracker.out.arrays()
        truth = gens[k].freq_hz(240.0 + o["t_s"]) + offs[k]
        err = (o["freq_hz"] + r.offset_hz - truth)[50:]
        sig = o["sigma_freq_hz"][50:]
        assert np.sqrt(np.mean(err**2)) < 1.5 * np.mean(sig)
        dop = [ob for ob in r.observations if ob.kind is ObsKind.DOPPLER]
        assert len(dop) > 30 and all(ob.sat_id.startswith("UNASSOCIATED:") for ob in dop)
        ob = dop[-1]
        f_true = gens[k].freq_hz(np.array([240.0 + ob.t_rx.seconds_since(START)]))[0] + offs[k] + 137.5e6
        assert ob.carrier_hz + ob.value == pytest.approx(f_true, abs=5 * ob.sigma)


def _pass(sat: str, aos_s: float, los_s: float, el_deg: float) -> PassInfo:
    return PassInfo(
        sat,
        1,
        "orbcomm",
        START.add_seconds(aos_s),
        START.add_seconds((aos_s + los_s) / 2),
        START.add_seconds(los_s),
        math.radians(el_deg),
        0.0,
        0.0,
        math.radians(10),
        7000.0,
        1.0,
    )


def test_scheduler_merges_overlaps() -> None:
    passes = [
        _pass("B", 900, 1500, 40),
        _pass("A", 0, 600, 30),
        _pass("C", 5000, 5600, 5),
        _pass("D", 1600, 2000, 50),
    ]
    jobs = plan_captures(passes, 137.5e6, 1.2288e6, pad_s=60, merge_gap_s=120, min_max_elevation_deg=10)
    assert [j.sats for j in jobs] == [["A"], ["B", "D"]]
    assert jobs[1].start.seconds_since(START) == pytest.approx(840) and jobs[1].stop.seconds_since(
        START
    ) == pytest.approx(2060)
    assert "2 jobs" in format_jobs(jobs)
