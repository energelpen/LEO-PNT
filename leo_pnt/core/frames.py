"""Reference-frame conversions (vectorised, SI units).

Frames:
- TEME: True Equator Mean Equinox, the output frame of SGP4.
- ITRS (ECEF): Earth-fixed. TEME -> ITRS uses GMST (IAU-82) rotation to the pseudo-Earth-fixed
  frame; polar motion is neglected (|xp|,|yp| < ~0.5 arcsec, i.e. < ~15 m at LEO radius).
  This matches Skyfield's default ITRS (no polar-motion table loaded) to the level measured
  in ``tests/test_frames.py``.
- GCRS (ECI): via Skyfield's frame rotation matrices (IAU 2000/2006 precession-nutation).
- ENU: local East-North-Up at a WGS-84 geodetic site.
- RIC: Radial / In-track / Cross-track of a satellite.

Arrays use a trailing axis of length 3 (``(..., 3)``) for vectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from leo_pnt.core.constants import OMEGA_E, SECONDS_PER_DAY, WGS84_A, WGS84_E2

F64 = NDArray[np.float64]

_J2000_JD = 2_451_545.0


def gmst82(jd_ut1: ArrayLike, fr_ut1: ArrayLike = 0.0) -> tuple[F64, F64]:
    """Greenwich mean sidereal time (IAU-82, as used with SGP4/TEME).

    Returns (theta [rad] in [0, 2pi), theta_dot [rad/s]).
    """
    jd = np.asarray(jd_ut1, dtype=np.float64)
    fr = np.asarray(fr_ut1, dtype=np.float64)
    t = ((jd - _J2000_JD) + fr) / 36525.0
    # Vallado (2006) eq. 3-45, seconds of time, with the day-fraction term split for precision.
    g = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * t + 0.093104 * t**2 - 6.2e-6 * t**3
    theta = np.mod(np.deg2rad(g / 240.0), 2.0 * np.pi)
    dg_dt = (876600.0 * 3600.0 + 8640184.812866) + 2.0 * 0.093104 * t - 3.0 * 6.2e-6 * t**2
    theta_dot = np.deg2rad(dg_dt / 240.0) / (36525.0 * SECONDS_PER_DAY)
    return theta, np.asarray(theta_dot, dtype=np.float64)


def _rot_z(angle: F64) -> F64:
    """Rotation matrices R3(angle) with shape (..., 3, 3) (frame rotation, passive)."""
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(angle), np.ones_like(angle)
    return np.stack([np.stack([c, s, z], -1), np.stack([-s, c, z], -1), np.stack([z, z, o], -1)], -2)


def teme_to_itrs(
    r_teme_m: ArrayLike, v_teme_mps: ArrayLike, jd_ut1: ArrayLike, fr_ut1: ArrayLike = 0.0
) -> tuple[F64, F64]:
    """TEME -> ITRS (ECEF) position [m] and velocity [m/s]; polar motion neglected.

    ``r``/``v`` have shape (..., 3); ``jd_ut1``/``fr_ut1`` broadcast against ``r[..., 0]``.
    """
    r = np.asarray(r_teme_m, dtype=np.float64)
    v = np.asarray(v_teme_mps, dtype=np.float64)
    theta, theta_dot = gmst82(jd_ut1, fr_ut1)
    theta = np.broadcast_to(theta, r.shape[:-1])
    theta_dot = np.broadcast_to(theta_dot, r.shape[:-1])
    rot = _rot_z(theta)
    r_e = np.einsum("...ij,...j->...i", rot, r)
    w = np.zeros(r.shape)
    w[..., 2] = theta_dot
    v_e = np.einsum("...ij,...j->...i", rot, v) - np.cross(w, r_e)
    return r_e, v_e


def itrs_to_teme(
    r_itrs_m: ArrayLike, v_itrs_mps: ArrayLike, jd_ut1: ArrayLike, fr_ut1: ArrayLike = 0.0
) -> tuple[F64, F64]:
    """Inverse of :func:`teme_to_itrs`."""
    r_e = np.asarray(r_itrs_m, dtype=np.float64)
    v_e = np.asarray(v_itrs_mps, dtype=np.float64)
    theta, theta_dot = gmst82(jd_ut1, fr_ut1)
    theta = np.broadcast_to(theta, r_e.shape[:-1])
    theta_dot = np.broadcast_to(theta_dot, r_e.shape[:-1])
    rot_t = np.swapaxes(_rot_z(theta), -1, -2)
    w = np.zeros(r_e.shape)
    w[..., 2] = theta_dot
    r = np.einsum("...ij,...j->...i", rot_t, r_e)
    v = np.einsum("...ij,...j->...i", rot_t, v_e + np.cross(w, r_e))
    return r, v


def _sky_rot(frame: Any, t: Any) -> F64:
    """Skyfield frame rotation (GCRS -> frame) as (N, 3, 3) (or (3, 3) for scalar time)."""
    m = np.asarray(frame.rotation_at(t), dtype=np.float64)
    return np.moveaxis(m, -1, 0) if m.ndim == 3 else m


def gcrs_to_itrs(r_gcrs_m: ArrayLike, t: Any) -> F64:
    """GCRS -> ITRS position via Skyfield (``t`` is a Skyfield Time, scalar or 1-D array)."""
    from skyfield.framelib import itrs

    rot = _sky_rot(itrs, t)
    out: F64 = np.einsum("...ij,...j->...i", rot, np.asarray(r_gcrs_m, dtype=np.float64))
    return out


def itrs_to_gcrs(r_itrs_m: ArrayLike, t: Any) -> F64:
    from skyfield.framelib import itrs

    rot_t = np.swapaxes(_sky_rot(itrs, t), -1, -2)
    out: F64 = np.einsum("...ij,...j->...i", rot_t, np.asarray(r_itrs_m, dtype=np.float64))
    return out


def teme_to_gcrs(r_teme_m: ArrayLike, t: Any) -> F64:
    """TEME -> GCRS position via Skyfield's TEME frame."""
    from skyfield.sgp4lib import TEME

    rot_t = np.swapaxes(_sky_rot(TEME, t), -1, -2)
    out: F64 = np.einsum("...ij,...j->...i", rot_t, np.asarray(r_teme_m, dtype=np.float64))
    return out


# ---- geodetic / local frames -----------------------------------------------------------


def geodetic_to_ecef(lat_rad: ArrayLike, lon_rad: ArrayLike, h_m: ArrayLike) -> F64:
    """WGS-84 geodetic (lat, lon [rad], ellipsoidal height [m]) -> ECEF [m], shape (..., 3)."""
    lat = np.asarray(lat_rad, dtype=np.float64)
    lon = np.asarray(lon_rad, dtype=np.float64)
    h = np.asarray(h_m, dtype=np.float64)
    sl = np.sin(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl**2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * sl
    return np.stack([x, y, z], axis=-1)


def ecef_to_geodetic(r_ecef_m: ArrayLike, iterations: int = 6) -> tuple[F64, F64, F64]:
    """ECEF [m] -> WGS-84 (lat [rad], lon [rad], h [m]); iterative, sub-mm after 5 iterations."""
    r = np.asarray(r_ecef_m, dtype=np.float64)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    h = np.zeros_like(p)
    for _ in range(iterations):
        sl = np.sin(lat)
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl**2)
        h = p / np.maximum(np.cos(lat), 1e-12) - n
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    # Near the poles use the z-based height formula for stability.
    sl = np.sin(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl**2)
    polar = np.abs(np.cos(lat)) < 1e-6
    h = np.where(polar, np.abs(z) / np.maximum(np.abs(sl), 1e-12) - n * (1.0 - WGS84_E2), h)
    return lat, lon, h


def ecef_to_enu_matrix(lat_rad: float, lon_rad: float) -> F64:
    """Rotation matrix ECEF -> ENU (rows are E, N, U unit vectors in ECEF)."""
    sl, cl = np.sin(lat_rad), np.cos(lat_rad)
    so, co = np.sin(lon_rad), np.cos(lon_rad)
    return np.array([[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]], dtype=np.float64)


def ecef_to_enu(r_ecef_m: ArrayLike, site_ecef_m: ArrayLike, lat_rad: float, lon_rad: float) -> F64:
    """ENU coordinates [m] of ECEF point(s) relative to a site."""
    d = np.asarray(r_ecef_m, dtype=np.float64) - np.asarray(site_ecef_m, dtype=np.float64)
    out: F64 = d @ ecef_to_enu_matrix(lat_rad, lon_rad).T
    return out


def enu_to_az_el_range(enu_m: ArrayLike) -> tuple[F64, F64, F64]:
    """ENU -> (azimuth [rad, from North towards East, 0..2pi), elevation [rad], range [m])."""
    e = np.asarray(enu_m, dtype=np.float64)
    rng = np.linalg.norm(e, axis=-1)
    az = np.mod(np.arctan2(e[..., 0], e[..., 1]), 2.0 * np.pi)
    el = np.arcsin(np.clip(e[..., 2] / np.maximum(rng, 1e-12), -1.0, 1.0))
    return az, el, rng


def ric_matrix(r_m: ArrayLike, v_mps: ArrayLike) -> F64:
    """Rotation from the inertial (or ECEF) frame to RIC, shape (..., 3, 3).

    R = r/|r|, C = (r x v)/|r x v|, I = C x R.
    """
    r = np.asarray(r_m, dtype=np.float64)
    v = np.asarray(v_mps, dtype=np.float64)
    rh = r / np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)
    ch = h / np.linalg.norm(h, axis=-1, keepdims=True)
    ih = np.cross(ch, rh)
    return np.stack([rh, ih, ch], axis=-2)


def earth_rotation_rate() -> float:
    """Nominal Earth rotation rate [rad/s] (WGS-84)."""
    return OMEGA_E
