"""Orbcomm subscriber-downlink front end (brief Section 8.1).

Pipeline (receive-only: only the carrier is measured; no message content is demodulated):

1. **Detect** - average a wideband PSD over the first ``detect_s`` seconds and find bumps
   above the noise floor (Orbcomm SDPSK occupies about 5 kHz).
2. **Channelise** - for each detected channel, mix it to 0 Hz with a continuous-phase NCO and
   decimate (two FIR stages, stateful across blocks) to ``fs_out = 4 * 4800 = 19.2 kHz``.
3. **Acquire** - 4th-power FFT acquisition in a small window around the detected peak, with a
   search over Doppler rate (or the TLE-predicted rate if given).
4. **Track** - :class:`~leo_pnt.dsp.tracking.KalmanCarrierTracker` on ``x**4``.
5. **Output** - ``Observation`` objects: DOPPLER and DOPPLER_RATE, decimated to ``obs_rate_hz``.

The transmit frequency of each channel is not known here, so ``carrier_hz`` is the channel
reference (detected peak rounded to ``ref_grid_hz``) and the observation value is
``f_received - carrier_hz``; the remaining constant offset is a per-satellite unknown that the
estimators absorb (state S). Satellite IDs are ``UNASSOCIATED:<reference kHz>`` until
association (Week 4).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import firwin, lfilter, welch

from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import Observation, ObsKind
from leo_pnt.dsp.acquisition import Acquisition, acquire
from leo_pnt.dsp.tracking import KalmanCarrierTracker, TrackerConfig
from leo_pnt.sdr.capture import Source

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]
SYMBOL_RATE = 4800.0


@dataclass(frozen=True)
class OrbcommFrontendConfig:
    fs_out_hz: float = 4 * SYMBOL_RATE
    detect_s: float = 2.0
    detect_threshold_db: float = 8.0
    min_separation_hz: float = 10e3
    channel_bw_hz: float = 5e3
    acq_block_s: float = 0.5
    acq_window_hz: float = 600.0
    fdot_search_hz_s: tuple[float, float, int] = (-40.0, 40.0, 17)
    obs_rate_hz: float = 1.0
    ref_grid_hz: float = 1e3
    lock_wait_s: float = 5.0  # drop a tracker with no lock over this span and re-acquire
    frontend_id: str = "orbcomm-sdr"
    tracker: dict[str, Any] = field(default_factory=dict)


class Decimator:
    """Stateful continuous-phase mixer + FIR decimation (one or two stages).

    Stage 1 (large factor) only protects against aliasing; stage 2 is the channel filter with
    passband ``bw_hz`` (one-sided). The NCO can be retuned between calls (:meth:`retune`)."""

    def __init__(self, fs_in: float, f_shift_hz: float, fs_out: float, bw_hz: float) -> None:
        ratio = fs_in / fs_out
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(f"fs_in/fs_out must be an integer, got {ratio}")
        d = round(ratio)
        if d <= 8:
            plan = [(d, bw_hz)]
        else:
            d2 = 4 if d % 4 == 0 else (2 if d % 2 == 0 else 1)
            plan = [(d // d2, 0.4 * fs_in / (d // d2)), (d2, bw_hz)]
        self.stages: list[tuple[int, F64]] = []
        fs = fs_in
        for dk, cutoff in plan:
            ntaps = (16 * dk) | 1
            self.stages.append((dk, np.asarray(firwin(ntaps, cutoff, fs=fs), dtype=np.float64)))
            fs /= dk
        self.zi = [np.zeros(t.size - 1, dtype=np.complex128) for _, t in self.stages]
        self.phase = [0 for _ in self.stages]
        self.fs_in = fs_in
        self.fs_out = fs_out
        self.decimation = d
        self.f_shift = f_shift_hz
        self._nco_cycles = 0.0
        self.n_in = 0

    def retune(self, delta_hz: float) -> None:
        self.f_shift += delta_hz

    def __call__(self, x: NDArray[np.complexfloating]) -> C128:
        n = np.arange(x.size)
        cyc = self._nco_cycles + self.f_shift * n / self.fs_in
        self._nco_cycles = float((self._nco_cycles + self.f_shift * x.size / self.fs_in) % 1.0)
        self.n_in += x.size
        y = np.asarray(x, dtype=np.complex128) * np.exp(-2j * np.pi * cyc)
        for i, (dk, taps) in enumerate(self.stages):
            y, self.zi[i] = lfilter(taps, 1.0, y, zi=self.zi[i])
            start = (-self.phase[i]) % dk
            out = y[start::dk]
            self.phase[i] = (self.phase[i] + y.size) % dk
            y = out
        return np.asarray(y, dtype=np.complex128)

    @property
    def group_delay_s(self) -> float:
        tot = 0.0
        fs = self.fs_in
        for dk, taps in self.stages:
            tot += (taps.size - 1) / 2 / fs
            fs /= dk
        return tot


def detect_channels(x: NDArray[np.complexfloating], fs: float, cfg: OrbcommFrontendConfig) -> list[float]:
    """Offsets [Hz] from the tuned centre of channels standing above the noise floor."""
    nper = int(2 ** math.ceil(math.log2(fs / 300.0)))
    f, p = welch(x, fs=fs, nperseg=nper, return_onesided=False, detrend=False)
    order = np.argsort(f)
    f, p = f[order], p[order]
    k = max(1, int(cfg.channel_bw_hz / (fs / nper)))
    sm = np.convolve(p, np.ones(k) / k, mode="same")
    floor = np.median(sm)
    snr = 10 * np.log10(sm / floor)
    edge = int(0.05 * f.size)
    found: list[float] = []
    for i in np.argsort(snr)[::-1]:
        if snr[i] < cfg.detect_threshold_db:
            break
        if i < edge or i >= f.size - edge:
            continue
        if all(abs(f[i] - g) >= cfg.min_separation_hz for g in found):
            found.append(float(f[i]))
    return sorted(found)


@dataclass
class ChannelResult:
    offset_hz: float
    ref_hz: float
    acquisition: Acquisition | None
    tracker: KalmanCarrierTracker | None
    observations: list[Observation]
    past: list[KalmanCarrierTracker] = field(default_factory=list)  # dropped after lock loss

    def trackers(self) -> list[KalmanCarrierTracker]:
        return self.past + ([self.tracker] if self.tracker is not None else [])

    def outputs(self) -> dict[str, F64]:
        """Tracker outputs of every lock attempt on this channel, concatenated in time."""
        arrs = [t.out.arrays() for t in self.trackers()]
        keys = list(arrs[0]) if arrs else ["t_s"]
        return {k: np.concatenate([a[k] for a in arrs]) if arrs else np.zeros(0) for k in keys}


def _acquire_with_rate(
    y: C128, fs: float, cfg: OrbcommFrontendConfig, fdot_hint: float | None
) -> tuple[Acquisition, float]:
    w = cfg.acq_window_hz
    rates = [fdot_hint] if fdot_hint is not None else list(np.linspace(*cfg.fdot_search_hz_s))
    best: tuple[Acquisition, float] | None = None
    for r in rates:
        a = acquire(y, fs, -w, w, power=4, fdot_hz_s=float(r))
        if best is None or a.peak_to_noise_db > best[0].peak_to_noise_db:
            best = (a, float(r))
    assert best is not None
    return best


Predictor = Callable[[float], tuple[float, float]]


def process_source(
    src: Source,
    duration_s: float,
    cfg: OrbcommFrontendConfig | None = None,
    channels_hz: list[float] | None = None,
    predict: dict[float, Predictor] | None = None,
    constellation: str = "orbcomm",
) -> list[ChannelResult]:
    """Run detection, channelisation, acquisition and tracking over ``duration_s`` of ``src``.

    ``channels_hz`` (offsets from the tuned centre) skips the wideband detection.
    ``predict[offset](t)`` -> (predicted Doppler [Hz], Doppler rate [Hz/s]) at ``t`` seconds after
    the recording start (from TLEs): while a channel is not yet tracked its NCO follows the
    prediction and acquisition searches only ``acq_window_hz`` around it (brief: no blind search).
    Unpredicted channels are searched around their channel centre over a grid of Doppler rates.

    The source is read in ``acq_block_s`` blocks that hold whole tracker blocks at the
    decimated rate, so the channel NCO can be re-centred on the tracked carrier at tracker block
    boundaries (the tracker is told, see ``KalmanCarrierTracker.retune``)."""
    cfg = cfg or OrbcommFrontendConfig()
    predict = predict or {}
    fs = src.sample_rate_hz
    start = src.start_time()
    if start is None:
        raise ValueError("source has no start time")
    tc = TrackerConfig(fs_hz=cfg.fs_out_hz, power=4, **cfg.tracker)
    n_trk = round(tc.t_int_s * cfg.fs_out_hz)
    dec = round(fs / cfg.fs_out_hz)
    block = round(cfg.acq_block_s * fs)
    n_head = round(cfg.detect_s * fs)
    for n in (block, n_head):
        if n % (dec * n_trk):
            raise ValueError("acq_block_s and detect_s must hold whole tracker blocks at the input rate")
    x = src.read(n_head)
    offsets = channels_hz if channels_hz is not None else detect_channels(x, fs, cfg)
    decs = [Decimator(fs, off, cfg.fs_out_hz, cfg.channel_bw_hz) for off in offsets]
    results = [
        ChannelResult(
            off, round((src.center_freq_hz + off) / cfg.ref_grid_hz) * cfg.ref_grid_hz, None, None, []
        )
        for off in offsets
    ]
    n_acq = round(cfg.acq_block_s * cfg.fs_out_hz)
    t_read = 0.0
    while x.size:
        t_mid = t_read + x.size / fs / 2
        for d, r in zip(decs, results, strict=True):
            pred = predict.get(r.offset_hz)
            if r.tracker is not None:
                res = r.tracker.residual_hz()
                if abs(res) > 5.0:
                    d.retune(res)
                    r.tracker.retune(res, d.group_delay_s)
                r.tracker.process(d(x))
                lk = r.tracker.out.locked
                n_wait = round(cfg.lock_wait_s / (tc.t_int_s * tc.output_every))
                if len(lk) >= n_wait and not any(lk[-n_wait:]):
                    r.past.append(r.tracker)  # lost (or never had) lock: back to acquisition
                    r.tracker = None
                continue
            rate_hint = None
            if pred is not None:
                f_p, rate_hint = pred(t_mid)
                d.f_shift = r.offset_hz + f_p
            seg = d(x)[-n_acq:]
            a, rate = _acquire_with_rate(seg, cfg.fs_out_hz, cfg, rate_hint)
            r.acquisition = a
            if a.detected:
                t_next = d.n_in / fs - d.group_delay_s  # time of the next decimated sample
                f_next = a.freq_hz + rate * (cfg.acq_block_s / 2)
                r.tracker = KalmanCarrierTracker(tc, f_next, t_next, rate)
                r.tracker.f_base_hz = d.f_shift - r.offset_hz
        t_read += x.size / fs
        if t_read >= duration_s - 1e-9:
            break
        x = src.read(min(block, round((duration_s - t_read) * fs)))
        if x.size < block:
            break
    for r in results:
        r.observations = tracker_observations(r, start, src.center_freq_hz, cfg, constellation)
    return results


def tracker_observations(
    r: ChannelResult, start: TimeTag, center_hz: float, cfg: OrbcommFrontendConfig, constellation: str
) -> list[Observation]:
    o = r.outputs()
    if o["t_s"].size == 0:
        return []
    step = max(1, round(1.0 / cfg.obs_rate_hz / (np.median(np.diff(o["t_s"])) if o["t_s"].size > 1 else 1.0)))
    sat = f"UNASSOCIATED:{r.ref_hz / 1e3:.0f}"
    obs: list[Observation] = []
    for k in range(0, o["t_s"].size, step):
        if not o["locked"][k]:
            continue
        t = start.add_seconds(float(o["t_s"][k]))
        f_rx = center_hz + r.offset_hz + float(o["freq_hz"][k])
        meta = {"channel_offset_hz": r.offset_hz, "correlated_s": 1.0 / cfg.obs_rate_hz}
        cn0 = float(o["cn0_dbhz"][k])
        for kind, value, sigma in (
            (ObsKind.DOPPLER, f_rx - r.ref_hz, float(o["sigma_freq_hz"][k])),
            (ObsKind.DOPPLER_RATE, float(o["freq_rate_hz_s"][k]), float(o["sigma_rate_hz_s"][k])),
        ):
            obs.append(
                Observation(t, sat, constellation, kind, value, sigma, r.ref_hz, cfg.frontend_id, cn0, meta)
            )
    return obs
