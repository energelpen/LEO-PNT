"""Lagrange interpolation of tabulated ephemerides."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

F64 = NDArray[np.float64]


def lagrange(t_tab: ArrayLike, y_tab: ArrayLike, t: ArrayLike, order: int = 8) -> F64:
    """Sliding-window Lagrange interpolation.

    Args:
        t_tab: (N,) strictly increasing sample times [s].
        y_tab: (N, ...) samples.
        t: (M,) query times [s], must lie within [t_tab[0], t_tab[-1]].
        order: polynomial order (uses ``order + 1`` nodes centred on each query).
    """
    tt = np.asarray(t_tab, dtype=np.float64)
    yy = np.asarray(y_tab, dtype=np.float64)
    q = np.atleast_1d(np.asarray(t, dtype=np.float64))
    if np.any(np.diff(tt) <= 0):
        raise ValueError("t_tab must be strictly increasing")
    if q.size and (float(np.min(q)) < tt[0] - 1e-9 or float(np.max(q)) > tt[-1] + 1e-9):
        raise ValueError("query outside tabulated span (no extrapolation)")
    n = min(order + 1, tt.size)
    idx = np.searchsorted(tt, q) - n // 2
    idx = np.clip(idx, 0, tt.size - n)
    out = np.empty((q.size, *yy.shape[1:]), dtype=np.float64)
    for k, (start, tq) in enumerate(zip(idx, q, strict=True)):
        nodes = tt[start : start + n]
        vals = yy[start : start + n]
        w = np.ones(n)
        for j in range(n):
            others = np.delete(nodes, j)
            w[j] = np.prod((tq - others) / (nodes[j] - others))
        out[k] = np.tensordot(w, vals, axes=(0, 0))
    return out
