"""Integrity: fault detection and exclusion (FDE) and protection levels (brief Section 7).

Two tools:

1. **Snapshot RAIM** for weighted least squares (:func:`wls_raim`): chi-square test on the
   weighted sum of squared residuals, iterative exclusion of the largest normalised residual,
   and the classic slope-based horizontal protection level
   ``HPL = max_i HSlope_i * sqrt(lambda)``, where ``lambda`` is the non-centrality at which a
   fault reaches the detection threshold with missed-detection probability ``p_md``.
2. **Innovation-based FDE for the EKF** (:func:`innovation_fde`, :func:`ekf_hpl`): the same
   test on the innovation vector of one update (NIS against chi-square), exclusion by the largest
   normalised innovation, and a protection level made of the fault-free bound
   ``K_ff * sigma_major`` and the worst single-measurement fault bound
   ``max_i |K_EN,i| sqrt(lambda) / sqrt((S^-1)_ii) + K_md * sigma_major``.

Limitation (stated, not hidden): the EKF protection level is a per-update (snapshot) bound. A
slowly growing fault that the filter absorbs over many epochs is not bounded by it; detecting
those needs solution separation over a bank of filters, which is listed as follow-up work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2, norm

F64 = NDArray[np.float64]


@lru_cache(maxsize=512)
def noncentrality(dof: int, p_fa: float, p_md: float) -> float:
    """lambda such that a chi-square(dof, lambda) statistic stays below the p_fa threshold
    with probability p_md."""
    t = float(chi2.ppf(1.0 - p_fa, dof))
    return float(brentq(lambda lam: ncx2.cdf(t, dof, lam) - p_md, 1e-9, 1e4))


def k_factor(p: float) -> float:
    """Two-sided Gaussian multiplier for probability ``p`` of exceeding."""
    return float(norm.isf(p / 2.0))


@dataclass
class RaimResult:
    x: F64
    excluded: list[int] = field(default_factory=list)
    test_stat: float = math.nan
    threshold: float = math.nan
    passed: bool = False
    hpl_m: float = math.inf
    available: bool = False  # enough redundancy to test (dof >= 1)


def _wls(h: F64, y: F64, w: F64) -> tuple[F64, F64]:
    hw = h.T * w
    cov = np.asarray(np.linalg.inv(hw @ h), dtype=np.float64)
    return cov @ (hw @ y), cov


def wls_raim(
    h: F64,
    y: F64,
    sigma: F64,
    en_rows: tuple[int, int] = (0, 1),
    p_fa: float = 1e-3,
    p_md: float = 1e-3,
    max_exclusions: int = 2,
) -> RaimResult:
    """Snapshot RAIM on a linearised problem ``y = H dx + e``, ``e ~ N(0, diag(sigma^2))``.

    ``en_rows`` are the indices of the east and north components in ``dx``."""
    keep = np.ones(y.size, dtype=bool)
    excluded: list[int] = []
    res = RaimResult(np.zeros(h.shape[1]))
    while True:
        hk, yk, sk = h[keep], y[keep], sigma[keep]
        w = 1.0 / sk**2
        dof = int(keep.sum()) - h.shape[1]
        x, cov = _wls(hk, yk, w)
        res.x, res.excluded = x, list(excluded)
        if dof < 1:
            res.available = False
            return res
        r = yk - hk @ x
        t = float(r @ (w * r))
        thr = float(chi2.ppf(1.0 - p_fa, dof))
        res.test_stat, res.threshold, res.available = t, thr, True
        s_mat = np.eye(yk.size) - hk @ cov @ (hk.T * w)  # residual projector
        a = cov @ (hk.T * w)
        s_ii = np.clip(np.diag(s_mat), 1e-12, None)
        slope = np.hypot(a[en_rows[0]], a[en_rows[1]]) * sk / np.sqrt(s_ii)
        res.hpl_m = float(np.max(slope) * math.sqrt(noncentrality(dof, p_fa, p_md)))
        if t <= thr:
            res.passed = True
            return res
        if len(excluded) >= max_exclusions:
            res.passed = False
            return res
        norm_r = np.abs(r) / (sk * np.sqrt(s_ii))
        idx_keep = np.flatnonzero(keep)
        bad = int(idx_keep[int(np.argmax(norm_r))])
        keep[bad] = False
        excluded.append(bad)


def innovation_fde(
    y: F64,
    s: F64,
    p_fa: float,
    max_exclusions: int = 2,
    groups: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.bool_], float, float]:
    """Innovation chi-square test with exclusion.

    ``y`` innovations, ``s`` their covariance. ``groups`` (e.g. satellite index per row) excludes
    every row of the worst group at once. Returns (rows kept, final NIS, threshold)."""
    keep = np.ones(y.size, dtype=bool)
    grp = np.arange(y.size) if groups is None else np.asarray(groups)
    n_ex = 0
    while True:
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            return keep, math.nan, math.nan
        sk = s[np.ix_(idx, idx)]
        yk = y[idx]
        si = np.linalg.inv(sk)
        nis = float(yk @ si @ yk)
        thr = float(chi2.ppf(1.0 - p_fa, idx.size))
        if nis <= thr or n_ex >= max_exclusions:
            return keep, nis, thr
        # normalised innovation of each row (Baarda-style w-test on the innovation)
        u = si @ yk
        w = np.abs(u) / np.sqrt(np.clip(np.diag(si), 1e-30, None))
        worst = grp[idx[int(np.argmax(w))]]
        keep &= grp != worst
        n_ex += 1


def ekf_hpl(
    p_en: F64,
    k_en: F64,
    s: F64,
    p_fa: float = 1e-3,
    p_md: float = 1e-3,
    p_ff: float = 1e-7,
) -> float:
    """Horizontal protection level of one EKF update.

    ``p_en`` 2x2 east/north covariance after the update, ``k_en`` (2, n) east/north rows of the
    gain, ``s`` (n, n) innovation covariance of the rows used."""
    sig_major = math.sqrt(max(float(np.max(np.linalg.eigvalsh(p_en))), 0.0))
    h0 = k_factor(p_ff) * sig_major
    n = s.shape[0]
    if n < 1:
        return h0
    si = np.linalg.inv(s)
    slope = np.hypot(k_en[0], k_en[1]) / np.sqrt(np.clip(np.diag(si), 1e-30, None))
    lam = noncentrality(n, p_fa, p_md)
    h1 = float(np.max(slope)) * math.sqrt(lam) + k_factor(p_md) * sig_major
    return max(h0, h1)
