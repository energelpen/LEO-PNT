"""SDR sample sources and SigMF recording (brief Section 7).

``Source`` is the small protocol every front end reads from. Hardware drivers are imported
lazily so the package works without them:

* :class:`RtlSdrSource` - RTL-SDR via ``pyrtlsdr`` (``pip install pyrtlsdr``, needs librtlsdr).
* :class:`SoapySource` - any SoapySDR device (Airspy, HackRF, SDRplay, ...).
* :class:`SyntheticSource` - sum of :class:`~leo_pnt.sim.iq_sim.IQGenerator` emitters at
  offsets from the tuned centre; used for tests and for the end-to-end synthetic demo.
* :class:`SigMFSource` - replays a recording.

Timing: hardware sources tag the recording start from the host clock when the first block
arrives. The host clock must be NTP- or GNSS-disciplined; the recorded ``time_sigma_s`` is
the stated uncertainty (default 20 ms for NTP), not a measured value.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.time import TimeTag
from leo_pnt.sdr.sigmf_io import SigMFInfo, iter_sigmf, read_sigmf_info, write_sigmf
from leo_pnt.sim.iq_sim import IQGenerator

C64 = NDArray[np.complex64]


class Source(Protocol):
    sample_rate_hz: float
    center_freq_hz: float

    def read(self, n: int) -> C64:
        """Return up to ``n`` consecutive samples (fewer, or zero, at end of stream)."""
        ...

    def start_time(self) -> TimeTag | None: ...

    def close(self) -> None: ...


class SyntheticSource:
    """Mixes several noise-free synthetic emitters (``add_noise=False``) at ``offsets_hz`` from
    the tuned centre and adds one complex white noise floor (N0 = 1/fs, unit variance per
    sample). Each emitter is scaled to its own ``cn0_dbhz``."""

    def __init__(
        self,
        generators: list[IQGenerator],
        offsets_hz: list[float],
        center_freq_hz: float,
        start: TimeTag | None = None,
        t0_s: float | None = None,
        seed: int = 0,
        cn0_profiles: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]] | None] | None = None,
    ) -> None:
        """``cn0_profiles[k] = (t_s, cn0_dbhz)`` makes emitter k's C/N0 vary with generator time
        (e.g. from a link budget along a pass); ``None`` keeps ``spec.cn0_dbhz``."""
        if not generators or len(generators) != len(offsets_hz):
            raise ValueError("need one offset per generator")
        fs = generators[0].spec.fs_hz
        if any(g.spec.fs_hz != fs for g in generators):
            raise ValueError("all generators must share fs")
        if any(g.spec.add_noise for g in generators):
            raise ValueError("generators must be built with add_noise=False")
        self._amp = [float(np.sqrt(10 ** (g.spec.cn0_dbhz / 10) / fs)) for g in generators]
        self._profiles = list(cn0_profiles) if cn0_profiles is not None else [None] * len(generators)
        self._rng = np.random.default_rng(seed)
        self.sample_rate_hz = fs
        self.center_freq_hz = center_freq_hz
        self._start = start
        self._offsets = offsets_hz
        self._its = [g.chunks(0.25, t0_s) for g in generators]
        self._buf = np.zeros(0, dtype=np.complex64)
        self._n = 0

    def _more(self) -> bool:
        parts = []
        for it, off, amp0, prof in zip(self._its, self._offsets, self._amp, self._profiles, strict=True):
            try:
                t, x = next(it)
            except StopIteration:
                return False
            amp: float | NDArray[np.float64] = amp0
            if prof is not None:
                amp = np.sqrt(10 ** (np.interp(t, prof[0], prof[1]) / 10) / self.sample_rate_hz)
            mix = np.exp(2j * np.pi * off * (np.arange(t.size) + self._n) / self.sample_rate_hz)
            parts.append(amp * x * mix)
        m = parts[0].size
        noise = (self._rng.normal(size=m) + 1j * self._rng.normal(size=m)) / np.sqrt(2)
        self._n += m
        self._buf = np.concatenate([self._buf, (np.sum(parts, axis=0) + noise).astype(np.complex64)])
        return True

    def read(self, n: int) -> C64:
        while self._buf.size < n and self._more():
            pass
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def start_time(self) -> TimeTag | None:
        return self._start

    def close(self) -> None:
        self._its = []


class SigMFSource:
    def __init__(self, path: str | Path, chunk_s: float = 0.5) -> None:
        self.info: SigMFInfo = read_sigmf_info(path)
        self.sample_rate_hz = self.info.sample_rate_hz
        self.center_freq_hz = self.info.center_freq_hz
        self._it = iter_sigmf(path, chunk_s)
        self._buf = np.zeros(0, dtype=np.complex64)

    def read(self, n: int) -> C64:
        while self._buf.size < n:
            try:
                _, x = next(self._it)
            except StopIteration:
                break
            self._buf = np.concatenate([self._buf, x])
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def start_time(self) -> TimeTag | None:
        return self.info.start

    def close(self) -> None:
        pass


class RtlSdrSource:  # pragma: no cover - needs hardware
    """RTL-SDR (pyrtlsdr). ``ppm`` is the known crystal correction; gain in dB or 'auto'."""

    def __init__(
        self,
        center_freq_hz: float,
        sample_rate_hz: float = 1.024e6,
        gain: float | str = "auto",
        ppm: int = 0,
        device_index: int = 0,
        time_sigma_s: float = 0.02,
    ) -> None:
        try:
            from rtlsdr import RtlSdr
        except ImportError as e:
            raise RuntimeError("pyrtlsdr not installed: pip install pyrtlsdr (and librtlsdr)") from e
        self._dev: Any = RtlSdr(device_index)
        self._dev.sample_rate = sample_rate_hz
        self._dev.center_freq = center_freq_hz
        if ppm:
            self._dev.freq_correction = ppm
        self._dev.gain = gain
        self.sample_rate_hz = float(self._dev.sample_rate)
        self.center_freq_hz = float(self._dev.center_freq)
        self._sigma = time_sigma_s
        self._start: TimeTag | None = None

    def read(self, n: int) -> C64:
        x = np.asarray(self._dev.read_samples(n), dtype=np.complex64)
        if self._start is None:
            self._start = TimeTag.now().add_seconds(-n / self.sample_rate_hz)
            self._start = TimeTag.from_datetime(self._start.to_datetime(), self._sigma)
        return x

    def start_time(self) -> TimeTag | None:
        return self._start

    def close(self) -> None:
        self._dev.close()


class SoapySource:  # pragma: no cover - needs hardware
    def __init__(
        self,
        center_freq_hz: float,
        sample_rate_hz: float,
        args: str = "",
        gain_db: float | None = None,
        time_sigma_s: float = 0.02,
    ) -> None:
        try:
            import SoapySDR
        except ImportError as e:
            raise RuntimeError("SoapySDR Python bindings not installed") from e
        self._s = SoapySDR
        self._dev: Any = SoapySDR.Device(args)
        rx = SoapySDR.SOAPY_SDR_RX
        self._dev.setSampleRate(rx, 0, sample_rate_hz)
        self._dev.setFrequency(rx, 0, center_freq_hz)
        if gain_db is not None:
            self._dev.setGain(rx, 0, gain_db)
        self._stream = self._dev.setupStream(rx, SoapySDR.SOAPY_SDR_CF32)
        self._dev.activateStream(self._stream)
        self.sample_rate_hz = float(self._dev.getSampleRate(rx, 0))
        self.center_freq_hz = float(self._dev.getFrequency(rx, 0))
        self._sigma = time_sigma_s
        self._start: TimeTag | None = None

    def read(self, n: int) -> C64:
        buf = np.empty(n, dtype=np.complex64)
        got = 0
        while got < n:
            sr = self._dev.readStream(self._stream, [buf[got:]], n - got)
            if sr.ret <= 0:
                break
            got += sr.ret
        if self._start is None:
            t = TimeTag.now().add_seconds(-got / self.sample_rate_hz)
            self._start = TimeTag.from_datetime(t.to_datetime(), self._sigma)
        return buf[:got]

    def start_time(self) -> TimeTag | None:
        return self._start

    def close(self) -> None:
        self._dev.deactivateStream(self._stream)
        self._dev.closeStream(self._stream)


def _stream(src: Source, n_total: int, block: int) -> Iterator[C64]:
    got = 0
    while got < n_total:
        x = src.read(min(block, n_total - got))
        if x.size == 0:
            return
        got += x.size
        yield x


def record(
    src: Source,
    path: str | Path,
    duration_s: float,
    *,
    description: str = "",
    hw: str = "",
    time_source: str = "host clock (NTP)",
    extra: dict[str, Any] | None = None,
    block_s: float = 0.25,
) -> SigMFInfo:
    """Record ``duration_s`` from ``src`` into a SigMF pair. The start time is fixed by the
    source when its first block arrives, so the metadata is rewritten after streaming."""
    n_total = round(duration_s * src.sample_rate_hz)
    block = max(1, round(block_s * src.sample_rate_hz))
    info = write_sigmf(
        path,
        _stream(src, n_total, block),
        src.sample_rate_hz,
        src.center_freq_hz,
        None,
        description=description,
        hw=hw,
        time_source=time_source,
        extra=extra,
    )
    start = src.start_time()
    if start is not None:  # add the datetime now that it is known
        import json

        meta = info.meta
        meta["captures"][0]["core:datetime"] = (
            start.to_datetime().isoformat(timespec="microseconds").replace("+00:00", "Z")
        )
        meta["global"]["leo_pnt:time_sigma_s"] = start.sigma_s
        info.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        info = read_sigmf_info(info.meta_path)
    return info
