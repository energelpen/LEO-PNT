"""Synthetic complex-baseband IQ with known truth (brief Section 8.7).

The carrier frequency (IF offset + Doppler + oscillator offset) is a smooth function of time,
given as a cubic spline of a truth Doppler profile; the carrier phase is its exact integral.
Supported modulations: ``tone``, ``bpsk``, ``sdpsk`` (Orbcomm-like symmetric differential PSK,
+-90 deg per bit), ``qpsk`` (Meteor-like), and ``burst`` (on/off keyed tone, Iridium-like).
Noise is complex AWGN set by C/N0 for unit carrier power. Optional amplitude/phase
scintillation (log-normal amplitude with S4, Gaussian phase with sigma_phi, first-order
Gauss-Markov with ``scint_tau_s``).

Generation is chunked (:meth:`IQGenerator.chunks`) so long passes never sit in memory.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter, upfirdn

F64 = NDArray[np.float64]
C64 = NDArray[np.complex64]


@dataclass(frozen=True)
class IQSpec:
    fs_hz: float
    duration_s: float
    if_hz: float = 0.0  # nominal carrier position in the complex baseband
    cn0_dbhz: float = 45.0
    modulation: str = "tone"
    symbol_rate: float = 4800.0
    rolloff: float = 0.4
    lo_offset_frac: float = 0.0  # receiver LO fractional error (shifts the received frequency)
    carrier_hz: float = 137.5e6  # RF carrier (for LO offset scaling)
    burst_period_s: float = 0.09
    burst_len_s: float = 0.0083
    s4: float = 0.0
    sigma_phi_rad: float = 0.0
    scint_tau_s: float = 1.0
    seed: int = 0
    add_noise: bool = True  # False: noise-free unit-power signal (mixers add common noise)


def rrc_taps(beta: float, sps: int, span: int = 8) -> F64:
    """Root-raised-cosine taps (unit energy)."""
    n = np.arange(-span * sps, span * sps + 1) / sps
    taps = np.zeros_like(n)
    for i, t in enumerate(n):
        if abs(t) < 1e-12:
            taps[i] = 1.0 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(t) - 1 / (4 * beta)) < 1e-9:
            taps[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
            )
        else:
            taps[i] = (np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta))) / (
                np.pi * t * (1 - (4 * beta * t) ** 2)
            )
    out: F64 = taps / np.sqrt(np.sum(taps**2))
    return out


class IQGenerator:
    """Chunked IQ generator for one emitter with a Doppler profile ``doppler_hz(t)``."""

    def __init__(self, spec: IQSpec, t_truth_s: F64, doppler_hz: F64) -> None:
        self.spec = spec
        self.spline = CubicSpline(t_truth_s, doppler_hz)
        self.phase_spline = self.spline.antiderivative()
        self.rng = np.random.default_rng(spec.seed)
        self._sym_phase = 0.0
        self._sym_carry = np.zeros(0, dtype=np.complex128)
        self._scint = np.zeros(2)

    def freq_hz(self, t: F64) -> F64:
        """Truth received frequency in the complex baseband [Hz] at times ``t``."""
        s = self.spec
        out: F64 = s.if_hz + self.spline(t) - s.lo_offset_frac * s.carrier_hz
        return out

    def phase_cycles(self, t: F64) -> F64:
        s = self.spec
        t0 = self.spline.x[0]
        out: F64 = (s.if_hz - s.lo_offset_frac * s.carrier_hz) * (t - t0) + self.phase_spline(t)
        return out

    def _modulation(self, n: int) -> NDArray[np.complex128]:
        s = self.spec
        if s.modulation in ("tone", "burst"):
            return np.ones(n, dtype=np.complex128)
        sps_f = s.fs_hz / s.symbol_rate
        if abs(sps_f - round(sps_f)) > 1e-9:
            raise ValueError("fs_hz must be an integer multiple of symbol_rate for PSK modulations")
        sps = round(sps_f)
        n_sym = -(-n // sps) + 1
        bits = self.rng.integers(0, 2, n_sym)
        if s.modulation == "bpsk":
            syms = np.where(bits == 1, 1.0, -1.0).astype(np.complex128)
        elif s.modulation == "sdpsk":
            dphi = np.where(bits == 1, np.pi / 2, -np.pi / 2)
            ph = self._sym_phase + np.cumsum(dphi)
            self._sym_phase = float(ph[-1] % (2 * np.pi))
            syms = np.exp(1j * ph)
        elif s.modulation == "qpsk":
            b2 = self.rng.integers(0, 4, n_sym)
            syms = np.exp(1j * (np.pi / 4 + np.pi / 2 * b2))
        else:
            raise ValueError(s.modulation)
        # upsample then RRC pulse shaping
        taps = rrc_taps(s.rolloff, sps)
        full = upfirdn(taps, syms, up=sps)  # polyphase: same result as zero-stuff + convolve
        off = (taps.size - 1) // 2  # 'same' alignment
        shaped = full[off : off + n_sym * sps] * np.sqrt(sps)  # unit mean power
        return np.asarray(shaped[:n], dtype=np.complex128)

    def _scintillation(self, n: int) -> NDArray[np.complex128]:
        s = self.spec
        if s.s4 <= 0 and s.sigma_phi_rad <= 0:
            return np.ones(n, dtype=np.complex128)
        a = np.exp(-1.0 / (s.scint_tau_s * s.fs_hz))
        w = self.rng.normal(size=(n, 2)) * np.sqrt(1 - a * a)
        x = np.empty((n, 2))
        for j in range(2):  # AR(1) via lfilter, continuing the state across chunks
            x[:, j], _ = lfilter([1.0], [1.0, -a], w[:, j], zi=[a * self._scint[j]])
        self._scint = x[-1].copy()
        sig_ln = np.sqrt(np.log(1 + s.s4**2)) if s.s4 > 0 else 0.0
        amp = np.exp(sig_ln * x[:, 0] - sig_ln**2)  # unit mean power
        ph = s.sigma_phi_rad * x[:, 1]
        return np.asarray(amp * np.exp(1j * ph), dtype=np.complex128)

    def chunks(self, chunk_s: float = 1.0, t_start: float | None = None) -> Iterator[tuple[F64, C64]]:
        """Yield (sample times [s], complex64 samples) chunks covering the spec duration."""
        s = self.spec
        t0 = float(self.spline.x[0]) if t_start is None else t_start
        n_total = round(s.duration_s * s.fs_hz)
        n_chunk = round(chunk_s * s.fs_hz)
        n0_var = 10 ** (-s.cn0_dbhz / 10) * s.fs_hz  # complex noise variance per sample
        for k0 in range(0, n_total, n_chunk):
            n = min(n_chunk, n_total - k0)
            t = t0 + (k0 + np.arange(n)) / s.fs_hz
            phase = 2 * np.pi * np.mod(self.phase_cycles(t), 1.0)
            sig = np.exp(1j * phase) * self._modulation(n) * self._scintillation(n)
            if s.modulation == "burst":
                on = np.mod(t - t0, s.burst_period_s) < s.burst_len_s
                sig = sig * on
            if s.add_noise:
                sig = sig + (self.rng.normal(size=n) + 1j * self.rng.normal(size=n)) * np.sqrt(n0_var / 2)
            yield t, sig.astype(np.complex64)

    def all_samples(self) -> tuple[F64, C64]:
        ts, xs = zip(*self.chunks(), strict=True)
        return np.concatenate(ts), np.concatenate(xs)
