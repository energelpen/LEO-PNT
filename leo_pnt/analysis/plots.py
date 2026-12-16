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


def antenna_summary_plot(
    pattern: object, freqs_hz: F64, s11_db: F64, path: Path, title: str, label: str
) -> None:
    """S11 vs frequency, azimuth-mean RHCP/LHCP gain vs elevation, and axial ratio vs elevation."""
    from leo_pnt.antennas.patterns import AntennaPattern

    assert isinstance(pattern, AntennaPattern)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    axs[0].plot(freqs_hz / 1e6, s11_db)
    axs[0].axvline(pattern.freq_hz / 1e6, color="k", lw=0.8, ls="--")
    axs[0].axhline(-10, color="r", lw=0.8, ls=":")
    axs[0].set_xlabel("Frequency [MHz]")
    axs[0].set_ylabel("S11 [dB] (50 ohm)")
    for pol in ("RHCP", "LHCP"):
        axs[1].plot(pattern.el_deg, pattern.azimuth_mean(pol), label=pol)
    axs[1].set_xlabel("Elevation [deg]")
    axs[1].set_ylabel("Realised gain, azimuth mean [dBi]")
    axs[1].set_ylim(-30, 10)
    axs[1].legend(fontsize=8)
    ar = pattern.axial_ratio_db()
    axs[2].plot(pattern.el_deg, np.min(ar, axis=1), label="best azimuth")
    axs[2].plot(pattern.el_deg, np.max(ar, axis=1), label="worst azimuth")
    axs[2].set_ylim(0, 30)
    axs[2].set_xlabel("Elevation [deg]")
    axs[2].set_ylabel("Axial ratio [dB]")
    axs[2].legend(fontsize=8)
    for a in axs:
        a.grid(True, alpha=0.3)
    fig.suptitle(f"{title} [{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def elevation_cuts(patterns: Mapping[str, object], pol: str, path: Path, title: str, label: str) -> None:
    from leo_pnt.antennas.patterns import AntennaPattern

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, p in patterns.items():
        assert isinstance(p, AntennaPattern)
        ax.plot(p.el_deg, p.azimuth_mean(pol), label=name)
    ax.set_xlim(0, 90)
    ax.set_ylim(-25, 8)
    ax.set_xlabel("Elevation [deg]")
    ax.set_ylabel(f"{pol} realised gain, azimuth mean [dBi]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def residual_plot(
    t_s: F64, resid: F64, sat_labels: Sequence[str], path: Path, title: str, label: str, unit: str = "Hz"
) -> None:
    """Post-fit residuals vs time, one colour per satellite."""
    fig, ax = plt.subplots(figsize=(8, 4))
    labs = np.asarray(sat_labels)
    for s in sorted(set(sat_labels)):
        m = labs == s
        ax.plot(t_s[m], resid[m], ".", ms=2, label=f"{s} (rms {np.sqrt(np.mean(resid[m] ** 2)):.3g} {unit})")
    ax.set_xlabel("Time since first observation [s]")
    ax.set_ylabel(f"Residual [{unit}]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, markerscale=4)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grid_cost_plot(
    lat: F64,
    lon: F64,
    cost: F64,
    marks: Mapping[str, tuple[float, float]],
    path: Path,
    title: str,
    label: str,
) -> None:
    """log10 grid-search cost with hypothesis/solution/truth markers."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    c = np.log10(np.maximum(cost, 1e-3))
    im = ax.pcolormesh(lon, lat, c, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="log10 cost")
    for i, (name, (la, lo)) in enumerate(marks.items()):
        ax.plot(
            lo,
            la,
            ["r*", "wo", "k^", "mx", "cs"][i % 5],
            ms=9,
            label=name,
            mfc="none" if i % 5 == 1 else None,
        )
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Latitude [deg]")
    ax.legend(fontsize=7)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def consistency_plot(
    t_s: F64,
    mean_nees: Mapping[str, F64],
    band: tuple[float, float],
    dof: int,
    path: Path,
    title: str,
    label: str,
) -> None:
    """Monte Carlo mean NEES vs time with the two-sided 95% band."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, v in mean_nees.items():
        ax.plot(t_s / 3600, v, lw=1, label=name)
    ax.axhspan(band[0], band[1], color="0.85", label="95% band", zorder=0)
    ax.axhline(dof, color="k", lw=0.6, ls="--")
    ax.set_xlabel("Time [h]")
    ax.set_ylabel(f"Mean NEES (dof {dof})")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_sigma_plot(
    t_s: F64,
    err_enu: F64,
    sig_enu: F64,
    path: Path,
    title: str,
    label: str,
    batch_rms: Sequence[float] | None = None,
) -> None:
    """Monte Carlo RMS error (solid) vs mean filter 1-sigma (dashed), per ENU axis."""
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    rms = np.sqrt(np.mean(err_enu**2, axis=0))
    sig = np.mean(sig_enu, axis=0)
    for i, (ax, n) in enumerate(zip(axs, "ENU", strict=True)):
        ax.plot(t_s / 3600, rms[:, i], lw=1, label="MC RMS error")
        ax.plot(t_s / 3600, sig[:, i], "--", lw=1, label="mean filter 1σ")
        if batch_rms is not None:
            ax.axhline(batch_rms[i], color="r", lw=0.8, label="batch LS RMS")
        ax.set_yscale("log")
        ax.set_ylabel(f"{n} [m]")
        ax.grid(True, alpha=0.3)
    axs[0].legend(fontsize=7)
    axs[-1].set_xlabel("Time [h]")
    axs[0].set_title(f"{title}\n[{label}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
