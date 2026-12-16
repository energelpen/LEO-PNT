"""Range, range-rate, Doppler and Doppler-rate models (ECEF, SI units).

Sign convention (fixed project-wide, see docs/MEASUREMENT_MODELS.md):

    f_D = f_received - f_carrier = -(f_c / c) * rho_dot

so an **approaching** satellite (rho_dot < 0) gives **positive** Doppler.

Clock terms (brief Section 6): with receiver fractional frequency error ``dtdot_r`` (positive =
receiver clock/LO fast) and satellite transmit fractional frequency error ``dtdot_s``::

    pseudorange_rate = rho_dot + c * (dtdot_r - dtdot_s)
    f_D_measured     = -(f_c / c) * pseudorange_rate

Light time and Earth rotation: the satellite state is given at the receive epoch ``t_rx`` in the
ECEF frame of ``t_rx``. It is moved back to the transmit epoch with a second-order Taylor
expansion (|tau| < 15 ms for LEO, so the truncation error is < 1 micrometre), then rotated by
the Sagnac angle ``omega_E * tau`` into the ECEF frame of ``t_rx`` and combined with the
receiver's inertial velocity (``v_r + omega x r_r``). The exact light-time derivative
``d t_tx / d t_rx = 1 - rho_dot / c`` is applied, which matters at the 0.1 m/s level.

Second-order relativistic terms (transverse Doppler, gravitational shift; ~1e-10 fractional) are
nearly constant per satellite and are absorbed by the satellite frequency-offset state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from leo_pnt.core.constants import J2, MU_E, OMEGA_E, WGS84_A, C

F64 = NDArray[np.float64]

_W = np.array([0.0, 0.0, OMEGA_E])


def gravity(r_m: ArrayLike, j2: bool = True) -> F64:
    """Gravitational acceleration (two-body + J2) [m/s^2]; same form in ECEF and inertial axes."""
    r = np.asarray(r_m, dtype=np.float64)
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    a: F64 = -MU_E * r / rn**3
    if j2:
        z2 = (r[..., 2:3] / rn) ** 2
        k = 1.5 * J2 * MU_E * WGS84_A**2 / rn**5
        a = a + k * r * np.concatenate([5 * z2 - 1, 5 * z2 - 1, 5 * z2 - 3], axis=-1)
    return a


def ecef_acceleration(r_m: ArrayLike, v_mps: ArrayLike, j2: bool = True) -> F64:
    """Satellite acceleration in ECEF [m/s^2]: gravity (+J2), Coriolis and centrifugal terms."""
    r = np.asarray(r_m, dtype=np.float64)
    v = np.asarray(v_mps, dtype=np.float64)
    w = np.broadcast_to(_W, r.shape)
    out: F64 = gravity(r, j2) - 2.0 * np.cross(w, v) - np.cross(w, np.cross(w, r))
    return out


@dataclass(frozen=True)
class RangeRate:
    """Geometric quantities between satellite(s) and receiver(s) (broadcast shapes).

    Vectors are expressed in the inertial frame momentarily aligned with ECEF at ``t_rx``.
    """

    rho_m: F64  # light-time range [m]
    rho_dot_mps: F64  # range rate [m/s] (d rho / d t_rx)
    rho_ddot_mps2: F64  # range acceleration [m/s^2]
    los: F64  # unit vector receiver -> satellite, (..., 3)
    r_s_tx: F64  # satellite position at transmit time [m]
    v_s_tx: F64  # satellite inertial velocity at transmit time [m/s]
    v_r_in: F64  # receiver inertial velocity at t_rx [m/s]
    a_rel: F64  # satellite minus receiver inertial acceleration [m/s^2]


def _rot_z_vec(vec: F64, angle: F64) -> F64:
    """Express vectors in a frame rotated about +z by ``angle`` (R3(angle) @ vec)."""
    c, s = np.cos(angle), np.sin(angle)
    x, y = vec[..., 0], vec[..., 1]
    return np.stack([c * x + s * y, -s * x + c * y, vec[..., 2]], axis=-1)


def range_rate(
    r_s: ArrayLike,
    v_s: ArrayLike,
    r_r: ArrayLike,
    v_r: ArrayLike | None = None,
    a_s: ArrayLike | None = None,
    light_time: bool = True,
) -> RangeRate:
    """Light-time range, range rate and range acceleration.

    Args:
        r_s, v_s: satellite ECEF position/velocity at the receive epoch, (..., 3).
        r_r, v_r: receiver ECEF position/velocity at the receive epoch, (..., 3).
        a_s: satellite ECEF acceleration (default: :func:`ecef_acceleration`).
        light_time: apply light-time and Sagnac corrections (False = instantaneous geometry).
    """
    rs = np.asarray(r_s, dtype=np.float64)
    vs = np.asarray(v_s, dtype=np.float64)
    rr = np.asarray(r_r, dtype=np.float64)
    vr = np.zeros_like(rr) if v_r is None else np.asarray(v_r, dtype=np.float64)
    acc = ecef_acceleration(rs, vs) if a_s is None else np.asarray(a_s, dtype=np.float64)
    shape = np.broadcast_shapes(rs.shape, rr.shape)
    w = np.broadcast_to(_W, shape)

    tau = np.linalg.norm(rs - rr, axis=-1) / C if light_time else np.zeros(shape[:-1])
    for _ in range(3 if light_time else 0):
        t = tau[..., None]
        r_tx = _rot_z_vec(rs - vs * t + 0.5 * acc * t**2, OMEGA_E * tau)
        tau = np.linalg.norm(r_tx - rr, axis=-1) / C
    t = tau[..., None]
    r_e = rs - vs * t + 0.5 * acc * t**2  # ECEF(t_tx)
    v_e = vs - acc * t
    r_tx = _rot_z_vec(r_e, OMEGA_E * tau)
    v_in = _rot_z_vec(v_e + np.cross(w, r_e), OMEGA_E * tau)
    a_in = _rot_z_vec(gravity(r_e), OMEGA_E * tau)
    vr_in = vr + np.cross(w, rr)
    ar_in = 2.0 * np.cross(w, vr) + np.cross(w, np.cross(w, rr))

    d = r_tx - rr
    rho = np.linalg.norm(d, axis=-1)
    u = d / rho[..., None]
    us = np.sum(u * v_in, axis=-1)
    ur = np.sum(u * vr_in, axis=-1)
    rho_dot = (us - ur) / (1.0 + us / C) if light_time else us - ur
    v_rel = v_in - vr_in
    rho_ddot = (
        np.sum(u * (a_in - ar_in), axis=-1)
        + (np.sum(v_rel**2, axis=-1) - np.sum(u * v_rel, axis=-1) ** 2) / rho
    )
    return RangeRate(rho, rho_dot, rho_ddot, u, r_tx, v_in, vr_in, a_in - ar_in)


def doppler_hz(rho_dot_mps: ArrayLike, carrier_hz: float) -> F64:
    """Doppler shift [Hz] for a range rate (positive when approaching)."""
    return np.asarray(-(carrier_hz / C) * np.asarray(rho_dot_mps, dtype=np.float64), dtype=np.float64)


def doppler_rate_hz_s(rho_ddot_mps2: ArrayLike, carrier_hz: float) -> F64:
    return np.asarray(-(carrier_hz / C) * np.asarray(rho_ddot_mps2, dtype=np.float64), dtype=np.float64)


def range_rate_jacobians(rr: RangeRate) -> tuple[F64, F64, F64, F64]:
    """Jacobians of rho_dot (brief Section 6), ignoring O(v/c) light-time factors.

    Returns (d/dr_r, d/dv_r, d/dr_s, d/dv_s), each (..., 3), with receiver quantities in ECEF
    (the receiver's inertial velocity contains omega x r_r, hence the extra term).
    """
    v_rel = rr.v_s_tx - rr.v_r_in
    u = rr.los
    proj = np.sum(u * v_rel, axis=-1, keepdims=True)
    g = (v_rel - proj * u) / rr.rho_m[..., None]
    w = np.broadcast_to(_W, u.shape)
    d_rr = -g - np.cross(u, w)
    d_rs = g + np.cross(u, w)  # satellite inertial velocity also contains omega x r_s
    return d_rr, -u, d_rs, u


def range_jacobian_receiver(rr: RangeRate) -> F64:
    """d rho / d r_r = -u."""
    return -rr.los
