"""Planar array factor for a small patch array (brief Section 15, C-band option).

Analytic only: identical elements, uniform amplitude and phase (beam at zenith), mutual coupling
and feed-network loss ignored. The element pattern comes from a saved openEMS run's azimuth-mean
gain, so the result is an estimate, labelled SIMULATED, not a full-wave array simulation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
C = 299792458.0


def array_factor(nx: int, ny: int, d_m: float, f_hz: float, el_rad: F64, az_rad: F64) -> F64:
    """|AF|² normalised so that it equals nx*ny at zenith (shape broadcast of el, az)."""
    k = 2 * np.pi * f_hz / C
    sin_t = np.cos(el_rad)  # theta from zenith
    u = k * d_m * sin_t * np.cos(az_rad)
    v = k * d_m * sin_t * np.sin(az_rad)

    def af1(n: int, psi: F64) -> F64:
        out = np.zeros_like(psi, dtype=complex)
        for i in range(n):
            out = out + np.exp(1j * i * psi)
        return np.asarray(np.abs(out) ** 2 / n, dtype=np.float64)

    return af1(nx, u) * af1(ny, v)


def array_gain_dbi(
    elem_el_deg: F64, elem_gain_dbi: F64, nx: int, ny: int, d_m: float, f_hz: float, n_az: int = 72
) -> tuple[F64, F64]:
    """Azimuth-mean array gain vs elevation: element gain + 10 log10(|AF|²) (normalised per element).

    Returns (elevation_deg, gain_dbi). Normalisation: with |AF|² / N the broadside gain is the
    element gain + 10 log10(N), which holds for spacings near half a wavelength or more (no
    grating lobes); coupling changes this by a fraction of a dB to a dB in practice.
    """
    el = np.radians(elem_el_deg)[:, None]
    az = np.linspace(0, 2 * np.pi, n_az, endpoint=False)[None, :]
    af = array_factor(nx, ny, d_m, f_hz, el, az)
    g = 10 ** (np.asarray(elem_gain_dbi)[:, None] / 10) * af
    return np.asarray(elem_el_deg, dtype=np.float64), 10 * np.log10(np.maximum(g.mean(axis=1), 1e-12))


def grating_lobe_free_spacing_m(f_hz: float, scan_deg: float = 0.0) -> float:
    """Largest spacing without a grating lobe in visible space for a beam scanned by ``scan_deg``."""
    lam = C / f_hz
    return float(lam / (1 + np.sin(np.radians(scan_deg))))
