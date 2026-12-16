"""Standard figures (matplotlib, Agg backend; files only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


def _ellipse(cov2: F64, k: float = 2.4477) -> F64:
    """Points of the k-sigma ellipse (k=2.4477 -> 95% for 2-D Gaussian)."""
    w, v = np.linalg.eigh(cov2)
    t = np.linspace(0, 2 * np.pi, 200)
    circ = np.stack([np.cos(t), np.sin(t)])
    out: F64 = (v @ np.diag(k * np.sqrt(np.maximum(w, 0))) @ circ).T
    return out


def error_scatter(err_enu: F64, cov_enu: F64, path: Path, title: str, label: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(err_enu[:, 0], err_enu[:, 1], s=8, alpha=0.6, label="Monte Carlo runs")
    e = _ellipse(cov_enu[:2, :2])
    ax.plot(e[:, 0], e[:, 1], "r-", label="CRLB 95% ellipse")
    ax.set_xlabel("East error [m]")
    ax.set_ylabel("North error [m]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def nees_hist(values: F64, dof: int, path: Path, title: str, label: str) -> None:
    from scipy.stats import chi2

    fig, ax = plt.subplots(figsize=(6, 4))
    v = np.asarray(values)
    hi = float(np.percentile(v, 99)) * 1.2
    ax.hist(v, bins=40, range=(0, hi), density=True, alpha=0.6, label="NEES samples")
    xs = np.linspace(0.01, hi, 300)
    ax.plot(xs, chi2.pdf(xs, dof), "r-", label=f"chi2({dof})")
    ax.set_xlabel("NEES")
    ax.legend(fontsize=8)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def time_series(
    t: F64,
    series: Mapping[str, F64],
    path: Path,
    title: str,
    label: str,
    ylabel: str,
    bounds: Mapping[str, F64] | None = None,
    logy: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, y in series.items():
        ax.plot(t, y, label=name, lw=1)
    for name, y in (bounds or {}).items():
        ax.plot(t, y, "--", lw=1, label=name)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cdf_plot(samples: Mapping[str, F64], path: Path, title: str, label: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, s in samples.items():
        x = np.sort(np.asarray(s))
        ax.plot(x, np.arange(1, x.size + 1) / x.size, label=name)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CDF")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar_plot(
    names: Sequence[str], values: Sequence[float], path: Path, title: str, label: str, ylabel: str
) -> None:
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(names)), 4))
    ax.bar(range(len(names)), values)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
