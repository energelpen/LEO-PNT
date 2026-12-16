"""Satellite orbit error in the RIC (radial, in-track, cross-track) frame with Hill/CW dynamics.

The error is the difference between the true orbit and the TLE/SGP4 orbit, written in the
RIC frame of the TLE satellite: ``dx = [dr_R, dr_I, dr_C, dv_R, dv_I, dv_C]`` [m, m/s], where
``dv`` is the rate of change of ``dr`` seen in the rotating RIC frame. It is propagated with the
Clohessy-Wiltshire (Hill) state-transition matrix for mean motion ``n`` (circular reference;
Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., Sec. 6.8).

Mapping to ECEF (receiver models need ECEF position and ECEF velocity of the satellite):

    r_true = r + Q dr
    v_true = v + Q (dv + w_n x dr) - w_E x (Q dr)

where ``Q = [R I C]`` (columns, ECEF), ``w_n = [0, 0, n]`` in RIC and ``w_E`` the Earth
rotation. The truth simulator and the filter use the same mapping.

TLE-age prior (:class:`TleAgeErrorModel`) is an **assumption** of order-of-magnitude values:
a TLE is typically quoted as ~1 km accurate at epoch, with in-track error growing by roughly
1-2 km per day in LEO. It must be calibrated against precise orbits (Orekit numerical
propagation or decoded broadcast ephemeris) before any accuracy claim on real data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import OMEGA_E

F64 = NDArray[np.float64]

_W = np.array([[0.0, -OMEGA_E, 0.0], [OMEGA_E, 0.0, 0.0], [0.0, 0.0, 0.0]])


def ric_basis(r_ecef: F64, v_ecef: F64) -> tuple[F64, F64]:
    """RIC basis ``Q`` (..., 3, 3) with columns R, I, C in ECEF, and mean motion ``n`` (...)."""
    r = np.asarray(r_ecef, dtype=np.float64)
    v_in = np.asarray(v_ecef, dtype=np.float64) + np.cross(np.array([0.0, 0.0, OMEGA_E]), r)
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v_in)
    hn = np.linalg.norm(h, axis=-1, keepdims=True)
    rhat = r / rn
    chat = h / hn
    ihat = np.cross(chat, rhat)
    q: F64 = np.stack([rhat, ihat, chat], axis=-1)
    n: F64 = hn[..., 0] / rn[..., 0] ** 2
    return q, n


def cw_stm(n: float, dt: float) -> F64:
    """Clohessy-Wiltshire state-transition matrix, state [x_R, y_I, z_C, xd, yd, zd]."""
    s, c = np.sin(n * dt), np.cos(n * dt)
    nt = n * dt
    phi = np.zeros((6, 6))
    phi[:3, :3] = [[4 - 3 * c, 0, 0], [6 * (s - nt), 1, 0], [0, 0, c]]
    phi[:3, 3:] = [[s / n, 2 * (1 - c) / n, 0], [-2 * (1 - c) / n, (4 * s - 3 * nt) / n, 0], [0, 0, s / n]]
    phi[3:, :3] = [[3 * n * s, 0, 0], [-6 * n * (1 - c), 0, 0], [0, 0, -n * s]]
    phi[3:, 3:] = [[c, 2 * s, 0], [-2 * s, 4 * c - 3, 0], [0, 0, c]]
    return phi


def ecef_maps(q: F64, n: F64) -> tuple[F64, F64, F64]:
    """Linear maps (..., 3, 3): d r_ecef/d dr, d v_ecef/d dr, d v_ecef/d dv."""
    om = np.zeros(q.shape)
    om[..., 0, 1] = -n
    om[..., 1, 0] = n  # skew([0, 0, n]) in RIC
    a_r = q
    a_vr: F64 = q @ om - _W @ q
    return a_r, a_vr, q


def apply_error(r: F64, v: F64, dx: F64) -> tuple[F64, F64]:
    """True ECEF states from TLE states ``r, v`` (..., 3) and RIC errors ``dx`` (..., 6)."""
    q, n = ric_basis(r, v)
    a_r, a_vr, a_vv = ecef_maps(q, n)
    dr, dv = dx[..., :3, None], dx[..., 3:, None]
    return r + (a_r @ dr)[..., 0], v + (a_vr @ dr + a_vv @ dv)[..., 0]


@dataclass(frozen=True)
class TleAgeErrorModel:
    """Prior on the RIC error of a TLE of a given age (ASSUMPTION; see module docstring)."""

    sigma_r_m: float = 100.0
    sigma_i0_m: float = 1000.0
    sigma_c_m: float = 300.0
    in_track_growth_m_per_day: float = 1500.0
    q_acc: float = 1e-10  # [m^2/s^3] white acceleration in the filter (unmodelled forces)

    def prior_cov(self, n: float, age_days: float) -> F64:
        """6x6 covariance; bounded CW motion plus a secular in-track drift of the given growth."""
        g = self.in_track_growth_m_per_day
        sig = np.array(
            [
                self.sigma_r_m,
                self.sigma_i0_m + g * age_days,
                self.sigma_c_m,
                n * self.sigma_r_m,
                n * self.sigma_c_m,
                g / 86400.0,
            ]
        )
        j = np.zeros((6, 6))  # params [x, y, z, xd, zd, drift] -> state
        j[0, 0] = j[1, 1] = j[2, 2] = j[3, 3] = 1.0
        j[4, 0] = -2.0 * n
        j[4, 5] = -1.0 / 3.0  # yd = -2 n x - drift/3  => secular in-track rate = drift
        j[5, 4] = 1.0
        out: F64 = j @ np.diag(sig**2) @ j.T
        return out

    def process_noise(self, dt: float) -> F64:
        q = np.zeros((6, 6))
        qa = self.q_acc
        q[:3, :3] = np.eye(3) * qa * dt**3 / 3
        q[:3, 3:] = q[3:, :3] = np.eye(3) * qa * dt**2 / 2
        q[3:, 3:] = np.eye(3) * qa * dt
        return q


def propagate_errors(dx0: F64, n: F64, t_s: F64) -> F64:
    """Deterministic CW propagation of per-satellite errors: (n_sat, 6) -> (n_sat, n_t, 6)."""
    out = np.zeros((dx0.shape[0], t_s.size, 6))
    for i in range(dx0.shape[0]):
        phi = np.stack([cw_stm(float(n[i]), float(t)) for t in t_s])
        out[i] = phi @ dx0[i]
    return out
