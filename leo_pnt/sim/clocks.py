"""Oscillator models from power-law (Allan) parameters.

Two-state clock: x = [bias b (s), drift d (s/s, fractional frequency)], with white frequency
noise (h0) driving the bias and random-walk frequency noise (h_-2) driving the drift
(e.g. Brown & Hwang). Continuous spectral densities:

    S_b = h0 / 2          [s^2/s]
    S_d = 2 pi^2 h_-2     [1/s]

Discrete process noise over dt:

    Q = [[S_b dt + S_d dt^3/3, S_d dt^2/2],
         [S_d dt^2/2,          S_d dt     ]]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class OscillatorProfile:
    name: str
    h0: float  # white frequency noise [s]
    h_m2: float  # random-walk frequency noise [1/s]
    initial_offset_sigma: float  # 1-sigma static fractional frequency offset (e.g. 0.5e-6 = 0.5 ppm)
    source: str = ""

    def q_matrix(self, dt: float) -> F64:
        sb = self.h0 / 2.0
        sd = 2.0 * math.pi**2 * self.h_m2
        return np.array([[sb * dt + sd * dt**3 / 3.0, sd * dt**2 / 2.0], [sd * dt**2 / 2.0, sd * dt]])

    def allan_deviation(self, tau: float) -> float:
        """ADEV from h0 and h_-2 only: sigma_y^2 = h0/(2 tau) + (2 pi^2/3) h_-2 tau."""
        return math.sqrt(self.h0 / (2 * tau) + (2 * math.pi**2 / 3) * self.h_m2 * tau)


# Typical values (order of magnitude, from the GNSS literature; NOT measured on our hardware).
TCXO = OscillatorProfile(
    "TCXO", 2e-19, 2e-20, 0.5e-6, "typical TCXO (Brown & Hwang Table 9.2 order of magnitude)"
)
OCXO = OscillatorProfile("OCXO", 8e-20, 4e-23, 0.05e-6, "typical OCXO (literature order of magnitude)")
CSAC = OscillatorProfile(
    "CSAC", 7.2e-21, 2.7e-27, 5e-10, "chip-scale atomic clock (literature order of magnitude)"
)
PROFILES = {p.name: p for p in (TCXO, OCXO, CSAC)}


def simulate_clock(
    profile: OscillatorProfile, t_s: F64, rng: np.random.Generator, x0: F64 | None = None
) -> F64:
    """Clock state realisation, shape (len(t_s), 2): [bias s, fractional frequency]."""
    t = np.asarray(t_s, dtype=np.float64)
    x = np.zeros((t.size, 2))
    x[0] = x0 if x0 is not None else [0.0, rng.normal(0.0, profile.initial_offset_sigma)]
    for k in range(1, t.size):
        dt = float(t[k] - t[k - 1])
        f = np.array([[1.0, dt], [0.0, 1.0]])
        q = profile.q_matrix(dt)
        x[k] = f @ x[k - 1] + rng.multivariate_normal(np.zeros(2), q)
    return x
