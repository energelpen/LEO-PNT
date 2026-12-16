"""Kalman-filter carrier tracking loop (brief Section 8.4).

The tracker correlates blocks of ``x**power`` (``power`` removes PSK modulation) against an NCO
driven by the filter state ``[phase (rad), omega (rad/s), omega_dot (rad/s^2)]`` (all in the
``power``-th harmonic domain). Each block gives a four-quadrant phase discriminator, used as a
scalar measurement of the mean phase error over the block (H = [1, T/2, T^2/6]) with variance
``R = 1 / (2 T C/N0)`` (thermal-noise phase variance of a block correlator). The process noise is
white frequency jerk. The filter covariance is the tracking-loop theory used to judge the
tracked Doppler error (Week 3 acceptance).

C/N0 comes from the narrowband-wideband power ratio (NWPR) method. Lock is declared when the
mean cosine of the discriminator over the last 20 blocks exceeds 0.6. Outputs are divided by
``power`` to refer them to the carrier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class TrackerConfig:
    fs_hz: float
    t_int_s: float = 0.02
    power: int = 1
    jerk_psd: float = 50.0  # (rad/s^3)^2/Hz on the power-domain omega_dot random walk
    cn0_init_dbhz: float = 40.0
    nwpr_blocks: int = 50
    nwpr_sub: int = 10
    lock_cos: float = 0.6
    output_every: int = 5  # report every N blocks (0.1 s at 20 ms)
    f0_sigma_hz: float = 2.0  # initial frequency uncertainty (carrier domain)
    fdot0_sigma_hz_s: float = 5.0


@dataclass
class TrackOutput:
    t_s: list[float] = field(default_factory=list)
    freq_hz: list[float] = field(default_factory=list)
    freq_rate_hz_s: list[float] = field(default_factory=list)
    phase_cycles: list[float] = field(default_factory=list)
    sigma_freq_hz: list[float] = field(default_factory=list)
    sigma_rate_hz_s: list[float] = field(default_factory=list)
    cn0_dbhz: list[float] = field(default_factory=list)
    locked: list[bool] = field(default_factory=list)

    def arrays(self) -> dict[str, F64]:
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.__dict__.items()}


class KalmanCarrierTracker:
    def __init__(self, cfg: TrackerConfig, f0_hz: float, t0_s: float, fdot0_hz_s: float = 0.0) -> None:
        self.cfg = cfg
        n = cfg.power
        self.x = np.array([0.0, 2 * math.pi * n * f0_hz, 2 * math.pi * n * fdot0_hz_s])
        self.P = np.diag(
            [
                math.pi**2,
                (2 * math.pi * n * cfg.f0_sigma_hz) ** 2,
                (2 * math.pi * n * cfg.fdot0_sigma_hz_s) ** 2,
            ]
        )
        self.t = t0_s  # time of the state (start of next block)
        self.f_base_hz = 0.0  # NCO retunes applied upstream (see :meth:`retune`)
        self.phase_total = 0.0  # unwrapped carrier phase of the power domain [rad]
        self.cn0_lin = 10 ** (cfg.cn0_init_dbhz / 10)
        self._buf = np.zeros(0, dtype=np.complex128)
        self._sub: list[complex] = []
        self._nbp: list[float] = []
        self._wbp: list[float] = []
        self._cos: list[float] = []
        self._k = 0
        self.out = TrackOutput()
        self.m = round(cfg.t_int_s * cfg.fs_hz)
        if self.m < cfg.nwpr_sub:
            raise ValueError("block too short")

    def retune(self, delta_hz: float, delay_s: float) -> None:
        """The upstream mixer moved down by ``delta_hz`` (signal now ``delta_hz`` lower), taking
        effect after the channel filter delay ``delay_s``. Call only at a block boundary.
        Reported frequencies stay absolute (``f_base_hz`` accumulates the shifts); the reported
        phase is relative to the upstream NCO once retunes are used."""
        if self._buf.size:
            raise RuntimeError("retune only at a block boundary")
        w = 2 * math.pi * self.cfg.power * delta_hz
        self.x[1] -= w
        self.x[0] += w * delay_s
        self.f_base_hz += delta_hz

    def residual_hz(self) -> float:
        return float(self.x[1] / (2 * math.pi * self.cfg.power))

    @property
    def buffered(self) -> int:
        return int(self._buf.size)

    def _f_q(self) -> tuple[F64, F64]:
        t = self.m / self.cfg.fs_hz
        f = np.array([[1, t, t * t / 2], [0, 1, t], [0, 0, 1]])
        q = self.cfg.jerk_psd * np.array(
            [[t**5 / 20, t**4 / 8, t**3 / 6], [t**4 / 8, t**3 / 3, t**2 / 2], [t**3 / 6, t**2 / 2, t]]
        )
        return f, q

    def process(self, x: NDArray[np.complexfloating]) -> None:
        """Feed consecutive samples (any chunk size)."""
        y = np.asarray(x, dtype=np.complex128) ** self.cfg.power
        self._buf = np.concatenate([self._buf, y])
        while self._buf.size >= self.m:
            blk, self._buf = self._buf[: self.m], self._buf[self.m :]
            self._block(blk)

    def _block(self, blk: NDArray[np.complex128]) -> None:
        cfg = self.cfg
        m = self.m
        t = m / cfg.fs_hz
        tau = np.arange(m) / cfg.fs_hz
        nco = self.x[0] + self.x[1] * tau + 0.5 * self.x[2] * tau**2
        prod = blk * np.exp(-1j * nco)
        z = prod.mean()
        # NWPR C/N0 bookkeeping
        subs = np.array([c.mean() for c in np.array_split(prod, cfg.nwpr_sub)])
        self._nbp.append(float(abs(subs.sum()) ** 2))
        self._wbp.append(float(np.sum(np.abs(subs) ** 2)))
        if len(self._nbp) >= cfg.nwpr_blocks:
            mu = np.mean(np.array(self._nbp) / np.array(self._wbp))
            t_sub = t / cfg.nwpr_sub
            if 1.0 < mu < cfg.nwpr_sub:
                self.cn0_lin = float((mu - 1) / (cfg.nwpr_sub - mu) / t_sub)
            self._nbp.clear()
            self._wbp.clear()
        e = math.atan2(z.imag, z.real)
        self._cos.append(math.cos(e))
        self._cos = self._cos[-20:]
        h = np.array([1.0, t / 2, t * t / 6])
        r = 1.0 / (2 * t * max(self.cn0_lin, 1.0))
        s = float(h @ self.P @ h) + r
        k = self.P @ h / s
        self.x = self.x + k * e
        i_kh = np.eye(3) - np.outer(k, h)
        self.P = i_kh @ self.P @ i_kh.T + r * np.outer(k, k)  # Joseph form
        # record the state at the block start (after update)
        self._k += 1
        if self._k % cfg.output_every == 0:
            n = cfg.power
            two_pi_n = 2 * math.pi * n
            o = self.out
            o.t_s.append(self.t)
            o.freq_hz.append(self.f_base_hz + self.x[1] / two_pi_n)
            o.freq_rate_hz_s.append(self.x[2] / two_pi_n)
            o.phase_cycles.append((self.phase_total + self.x[0]) / two_pi_n)
            o.sigma_freq_hz.append(math.sqrt(self.P[1, 1]) / two_pi_n)
            o.sigma_rate_hz_s.append(math.sqrt(self.P[2, 2]) / two_pi_n)
            o.cn0_dbhz.append(10 * math.log10(max(self.cn0_lin, 1e-3)))
            o.locked.append(float(np.mean(self._cos)) > cfg.lock_cos)
        # propagate to the next block start
        f, q = self._f_q()
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + q
        self.P = 0.5 * (self.P + self.P.T)
        # keep the phase state small; accumulate the integer part
        wrap = 2 * math.pi * math.floor(self.x[0] / (2 * math.pi))
        self.phase_total += wrap
        self.x[0] -= wrap
        self.t += t


def pll_jitter_theory(bn_hz: float, cn0_dbhz: float, t_int_s: float) -> float:
    """Thermal-noise phase jitter of a PLL [rad]: sqrt(Bn/CN0 (1 + 1/(2 T CN0)))."""
    c = 10 ** (cn0_dbhz / 10)
    return math.sqrt(bn_hz / c * (1 + 1 / (2 * t_int_s * c)))


def squaring_loss_cn0(cn0_dbhz: float, power: int, bandwidth_hz: float) -> float:
    """Approximate effective C/N0 after raising to ``power`` (tone after n-th power law),
    for predicting tracking performance: SNR_out ~ SNR_in^n / (n! * (1 + ...)) in the low-SNR
    limit. Returned in dB-Hz; only used as a planning aid (the tracker measures C/N0 itself)."""
    c = 10 ** (cn0_dbhz / 10)
    snr = c / bandwidth_hz
    # n-th power of signal+noise: dominant output noise term n! * N^n plus cross terms
    noise = sum(math.comb(power, k) ** 2 * math.factorial(power - k) * snr**k for k in range(power))
    out_snr = snr**power / noise
    return 10 * math.log10(out_snr * bandwidth_hz)
