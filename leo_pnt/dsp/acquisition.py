"""FFT-based carrier acquisition, windowed by the predicted Doppler (no blind search).

For suppressed-carrier modulations the signal is raised to the power ``n`` first (2 for BPSK,
4 for QPSK and Orbcomm's SDPSK), which turns the carrier into a tone at ``n * f``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Acquisition:
    detected: bool
    freq_hz: float  # carrier frequency estimate (already divided by n)
    peak_to_noise_db: float
    threshold_db: float
    power: int
    search_lo_hz: float
    search_hi_hz: float


def acquire(
    x: NDArray[np.complexfloating],
    fs_hz: float,
    f_lo_hz: float,
    f_hi_hz: float,
    power: int = 1,
    threshold_db: float = 13.0,
    zero_pad: int = 4,
    fdot_hz_s: float = 0.0,
) -> Acquisition:
    """Search for the strongest tone of ``x**power`` in [n f_lo, n f_hi].

    ``fdot_hz_s`` (e.g. the TLE-predicted Doppler rate) de-chirps the block about its centre,
    so the returned frequency refers to the **centre** of the block.
    """
    if f_hi_hz <= f_lo_hz:
        raise ValueError("empty search window")
    xx = np.asarray(x, dtype=np.complex128)
    if fdot_hz_s:
        tc = (np.arange(xx.size) - (xx.size - 1) / 2) / fs_hz
        xx = xx * np.exp(-1j * np.pi * fdot_hz_s * tc**2)
    y = xx**power
    y = y * np.hanning(y.size)
    nfft = int(2 ** np.ceil(np.log2(y.size * zero_pad)))
    spec = np.abs(np.fft.fft(y, nfft)) ** 2
    freqs = np.fft.fftfreq(nfft, 1 / fs_hz)
    lo, hi = power * f_lo_hz, power * f_hi_hz
    # alias the window into the FFT range
    fw = ((freqs - lo) % fs_hz) + lo
    win = (fw >= lo) & (fw <= hi)
    if not np.any(win):
        raise ValueError("search window outside the sampled band")
    idx = np.flatnonzero(win)
    k = idx[np.argmax(spec[idx])]
    # parabolic interpolation of the peak
    km, kp = (k - 1) % nfft, (k + 1) % nfft
    a, b, c = np.log(spec[km] + 1e-30), np.log(spec[k] + 1e-30), np.log(spec[kp] + 1e-30)
    delta = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    f_peak = fw[k] + delta * fs_hz / nfft
    noise = float(np.median(spec[idx]))
    pnr = 10 * np.log10(spec[k] / max(noise, 1e-30))
    return Acquisition(
        bool(pnr >= threshold_db), float(f_peak / power), float(pnr), threshold_db, power, f_lo_hz, f_hi_hz
    )


def doppler_window(predicted_hz: F64, margin_hz: float) -> tuple[float, float]:
    """Search window from TLE-predicted Doppler over the dwell plus an oscillator margin."""
    p = np.asarray(predicted_hz, dtype=np.float64)
    return float(np.min(p) - margin_hz), float(np.max(p) + margin_hz)
