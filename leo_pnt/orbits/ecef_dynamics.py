"""Orbit dynamics in the rotating ECEF frame: two-body + J2 + Coriolis/centrifugal terms.

Used for the LEO-to-LEO (CubeSat receiver) scenario (brief Week 11): the truth trajectory is
integrated with these equations and the EKF ``orbit`` motion model uses the same force model,
with white acceleration noise standing in for drag, higher harmonics and solar pressure.
Frame: ECEF (ITRF axes, Earth rotation about z at OMEGA_E, polar motion ignored). Time: seconds.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import J2, MU_E, OMEGA_E, WGS84_A

F64 = NDArray[np.float64]
_W = np.array([0.0, 0.0, OMEGA_E])


def accel_ecef(r: F64, v: F64) -> F64:
    """Acceleration [m/s^2] in ECEF for position ``r`` and ECEF velocity ``v`` (shape (3,))."""
    x, y, z = r
    rn = float(np.linalg.norm(r))
    a = -MU_E * r / rn**3
    k = 1.5 * J2 * MU_E * WGS84_A**2 / rn**5
    zr2 = 5.0 * z * z / (rn * rn)
    a = a + k * np.array([x * (zr2 - 1.0), y * (zr2 - 1.0), z * (zr2 - 3.0)])
    return np.asarray(a - 2.0 * np.cross(_W, v) - np.cross(_W, np.cross(_W, r)), dtype=np.float64)


def _deriv(s: F64, drag_mps2: float = 0.0) -> F64:
    a = accel_ecef(s[:3], s[3:])
    if drag_mps2:
        a = a - drag_mps2 * s[3:] / np.linalg.norm(s[3:])  # opposite the velocity w.r.t. the air
    return np.concatenate([s[3:], a])


def propagate(s: F64, dt: float, max_step: float = 10.0, drag_mps2: float = 0.0) -> F64:
    """RK4 propagation of the state [r, v] (6,) by ``dt`` seconds (optional constant drag)."""
    n = max(1, int(np.ceil(abs(dt) / max_step)))
    h = dt / n
    x = np.array(s, dtype=np.float64)
    for _ in range(n):
        k1 = _deriv(x, drag_mps2)
        k2 = _deriv(x + 0.5 * h * k1, drag_mps2)
        k3 = _deriv(x + 0.5 * h * k2, drag_mps2)
        k4 = _deriv(x + h * k3, drag_mps2)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def step_with_stm(s: F64, dt: float) -> tuple[F64, F64]:
    """Propagated state and its 6x6 state-transition matrix (central differences)."""
    s1 = propagate(s, dt)
    phi = np.zeros((6, 6))
    for i in range(6):
        d = 1.0 if i < 3 else 1e-3
        e = np.zeros(6)
        e[i] = d
        phi[:, i] = (propagate(s + e, dt) - propagate(s - e, dt)) / (2 * d)
    return s1, phi


def circular_orbit_state(alt_m: float, inc_deg: float, raan_deg: float = 0.0, u_deg: float = 0.0) -> F64:
    """ECEF [r, v] at t = 0 of a circular orbit (ECEF = ECI at t = 0)."""
    a = WGS84_A + alt_m
    n = np.sqrt(MU_E / a**3)
    i, o, u = np.radians([inc_deg, raan_deg, u_deg])
    r_pf = a * np.array([np.cos(u), np.sin(u), 0.0])
    v_pf = a * n * np.array([-np.sin(u), np.cos(u), 0.0])
    ro = np.array([[np.cos(o), -np.sin(o), 0], [np.sin(o), np.cos(o), 0], [0, 0, 1]])
    ri = np.array([[1, 0, 0], [0, np.cos(i), -np.sin(i)], [0, np.sin(i), np.cos(i)]])
    m = ro @ ri
    r = m @ r_pf
    v_eci = m @ v_pf
    return np.concatenate([r, v_eci - np.cross(_W, r)])
