"""Parallel Monte Carlo runner with reproducible per-run seeds."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any, TypeVar

import numpy as np

R = TypeVar("R")


def run_seeds(master_seed: int, n: int) -> list[int]:
    """Independent child seeds derived from one master seed (numpy SeedSequence)."""
    ss = np.random.SeedSequence(master_seed)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(n)]


def run_monte_carlo(fn: Callable[[int], R], n_runs: int, master_seed: int = 0, workers: int = 1) -> list[R]:
    """Call ``fn(seed)`` for ``n_runs`` seeds; ``workers > 1`` uses processes (fn must pickle)."""
    seeds = run_seeds(master_seed, n_runs)
    if workers <= 1:
        return [fn(s) for s in seeds]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, seeds))


def summarize(values: Any) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "rms": float(np.sqrt(np.mean(v**2))),
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
    }
