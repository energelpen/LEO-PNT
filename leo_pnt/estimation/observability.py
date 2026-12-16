"""Cramer-Rao lower bound, observability and consistency statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

F64 = NDArray[np.float64]


def crlb(information: F64) -> F64:
    """CRLB covariance = inverse Fisher information (pseudo-inverse if singular)."""
    try:
        out: F64 = np.asarray(np.linalg.inv(information), dtype=np.float64)
    except np.linalg.LinAlgError:
        out = np.asarray(np.linalg.pinv(information), dtype=np.float64)
    return out


def observability_rank(information: F64, rel_tol: float = 1e-10) -> tuple[int, F64]:
    """Numerical rank and normalised singular values of the information matrix."""
    s = np.asarray(np.linalg.svd(information, compute_uv=False), dtype=np.float64)
    sn = s / s[0] if s[0] > 0 else s
    return int(np.sum(sn > rel_tol)), sn


def nees(err: F64, cov: F64) -> F64:
    """Normalised estimation error squared for each row of ``err`` (N, n) with cov (n, n) or (N, n, n)."""
    e = np.atleast_2d(err)
    c = np.broadcast_to(cov, (e.shape[0], e.shape[1], e.shape[1]))
    out: F64 = np.einsum("ni,ni->n", e, np.linalg.solve(c, e[..., None])[..., 0])
    return out


@dataclass(frozen=True)
class ConsistencyTest:
    mean: float
    lower: float
    upper: float
    dof: int
    n: int

    @property
    def passed(self) -> bool:
        return self.lower <= self.mean <= self.upper


def mean_chi2_test(values: F64, dof: int, confidence: float = 0.95) -> ConsistencyTest:
    """Two-sided test that the mean of ``n`` chi2(dof) samples is consistent (Bar-Shalom)."""
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    a = (1 - confidence) / 2
    lo = chi2.ppf(a, dof * n) / n
    hi = chi2.ppf(1 - a, dof * n) / n
    return ConsistencyTest(float(v.mean()), float(lo), float(hi), dof, n)


def doppler_dop(los: F64, rel_vel: F64, rho: F64) -> F64:
    """Doppler-DOP matrix for a static receiver: rows of G are d(rho_dot)/d(r_r) plus a clock
    drift column; returns (G^T G)^-1 (unit-variance range-rate noise, units m^2/(m/s)^2)."""
    proj = np.sum(los * rel_vel, axis=1, keepdims=True)
    g = -(rel_vel - proj * los) / rho[:, None]
    big_g = np.hstack([g, np.ones((g.shape[0], 1))])
    return crlb(big_g.T @ big_g)


def range_dop(los: F64) -> F64:
    big_g = np.hstack([-los, np.ones((los.shape[0], 1))])
    return crlb(big_g.T @ big_g)
