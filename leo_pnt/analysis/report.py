"""Weekly figure sets: ``leo-pnt report --week N`` (and ``--all``).

Every figure is built by code from saved runs in ``results/`` (their metrics, CSVs and PNGs),
or recomputed deterministically from a saved run's configuration (TLE fixture, site, times).
Figures whose source data are git-ignored (synthetic IQ under ``data/``) are skipped with a
note if the data are missing; regenerate the data with the command shown in the weekly report.
Each figure's title carries its label (SIMULATED or REAL DATA). Output goes to
``docs/weekly/figures/WEEK_XX/`` and the list is embedded in ``docs/weekly/WEEK_XX.md``
between ``<!-- figures:begin -->`` and ``<!-- figures:end -->``.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
DPI = 110
FIXTURE_TLE = "tests/fixtures/orbcomm_2026-12-16.tle"


@dataclass(frozen=True)
class Figure:
    file: str
    caption: str


class _Ctx:
    def __init__(self, root: Path, week: int) -> None:
        self.root = root
        self.week = week
        self.out = root / "docs" / "weekly" / "figures" / f"WEEK_{week:02d}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.figs: list[Figure] = []
        self.notes: list[str] = []

    def run(self, name: str) -> Path | None:
        hits = sorted((self.root / "results").glob(f"*_{name}"))
        return hits[-1] if hits else None

    def metrics(self, name: str) -> dict[str, Any] | None:
        d = self.run(name)
        if d is None or not (d / "metrics.json").exists():
            self.notes.append(f"missing run `{name}`")
            return None
        m: dict[str, Any] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        return m

    def metrics_map(self, runs: dict[Any, str]) -> dict[Any, dict[str, Any]]:
        out: dict[Any, dict[str, Any]] = {}
        for k, r in runs.items():
            m = self.metrics(r)
            if m is not None:
                out[k] = m
        return out

    def save(self, fig: Any, file: str, caption: str, dpi: int = DPI) -> None:
        fig.tight_layout()
        fig.savefig(self.out / file, dpi=dpi)
        plt.close(fig)
        self.figs.append(Figure(file, caption))

    def copy(self, run: str, png: str, file: str, caption: str) -> None:
        d = self.run(run)
        if d is None or not (d / png).exists():
            self.notes.append(f"missing `{run}/{png}`")
            return
        shutil.copyfile(d / png, self.out / file)
        self.figs.append(Figure(file, caption))


def _title(ax: Any, text: str, label: str) -> None:
    ax.set_title(f"{text}\n[{label}]", fontsize=10)


def _orbcomm_tracks(root: Path, start_iso: str, hours: float, step_s: float) -> tuple[list[str], F64, Any]:
    from leo_pnt.channel.geometry import look_angles
    from leo_pnt.core.config import load_site
    from leo_pnt.core.time import TimeTag, UtcGrid
    from leo_pnt.orbits.sgp4_prop import propagate_itrs
    from leo_pnt.orbits.tle import load_tle_file

    recs = load_tle_file(root / FIXTURE_TLE)
    site = load_site(root / "configs/site.yaml").geodetic()
    grid = UtcGrid.build(TimeTag.from_iso(start_iso), hours * 3600.0, step_s)
    prop = propagate_itrs(recs, grid)
    la = look_angles(prop.pos_m, prop.vel_mps, site)
    return [r.name for r in recs], grid.offsets_s(), (prop, la)


# ----------------------------------------------------------------------------- week 1
def week1(c: _Ctx) -> None:
    from leo_pnt.core.frames import ecef_to_geodetic

    lab = "SIMULATED: SGP4 prediction from real published TLEs, Greenwich test site"
    names, t, (_prop, la) = _orbcomm_tracks(c.root, "2026-12-16T06:00:00Z", 6.0, 20.0)
    el = np.degrees(la.elevation_rad)
    az = la.azimuth_rad
    fig = plt.figure(figsize=(6, 6))
    ax: Any = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    for i, n in enumerate(names):
        m = el[i] >= 10.0
        if m.any():
            ax.plot(
                np.where(m, az[i], np.nan),
                np.where(m, 90 - el[i], np.nan),
                lw=1,
                label=n.replace("ORBCOMM ", ""),
            )
    ax.set_rlim(0, 80)
    ax.set_yticks([0, 30, 60, 80])
    ax.set_yticklabels(["90°", "60°", "30°", "10°"])
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(1.0, 0.0))
    _title(ax, "Orbcomm sky plot, 06:00-12:00 UTC 2026-12-16, above 10°", lab)
    c.save(
        fig, "w1_skyplot.png", "Sky plot of Orbcomm passes over 6 h (SGP4 from the checked-in TLE fixture)."
    )

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    f = 137.5e6
    for i, n in enumerate(names):
        m = el[i] >= 0.0
        if np.any(el[i] >= 10.0):
            axs[0].plot(t / 3600, np.where(m, el[i], np.nan), lw=1, label=n.replace("ORBCOMM ", ""))
            axs[1].plot(t / 3600, np.where(m, -f / 299792458.0 * la.range_rate_mps[i], np.nan), lw=1)
    axs[0].axhline(10, color="k", lw=0.6, ls="--")
    axs[0].set_ylabel("Elevation [deg]")
    axs[1].set_ylabel("Doppler at 137.5 MHz [Hz]")
    axs[1].set_xlabel("Hours after 06:00 UTC")
    axs[0].legend(fontsize=6, ncol=4)
    for a in axs:
        a.grid(True, alpha=0.3)
    _title(axs[0], "Elevation and geometric Doppler vs time", lab)
    c.save(
        fig,
        "w1_elevation_doppler.png",
        "Elevation and geometric Doppler (137.5 MHz nominal carrier) for each pass.",
    )

    names2, _t2, (prop2, _) = _orbcomm_tracks(c.root, "2026-12-16T06:00:00Z", 2.0, 30.0)
    lat, lon, _ = ecef_to_geodetic(prop2.pos_m)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, n in enumerate(names2):
        lo = np.degrees(lon[i])
        lo = np.where(np.abs(np.diff(lo, prepend=lo[0])) > 180, np.nan, lo)
        ax.plot(lo, np.degrees(lat[i]), lw=0.8, label=n.replace("ORBCOMM ", ""))
    ax.plot(-0.0005, 51.4769, "k*", ms=10, label="test site")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Latitude [deg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, ncol=5, loc="lower left")
    _title(ax, "Orbcomm ground tracks, 06:00-08:00 UTC", lab)
    c.save(fig, "w1_ground_tracks.png", "Sub-satellite ground tracks over 2 h.")

    m = c.metrics("week01_validation")
    if m:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        items = {
            "ITRS position max [m]": m["itrs_pos_diff_m"]["max"],
            "ITRS velocity max [m/s]": m["itrs_vel_diff_mps"]["max"],
            "AOS time max [s]": m["pass_time_diff_s_max"]["aos"],
            "TCA time max [s]": m["pass_time_diff_s_max"]["tca"],
            "LOS time max [s]": m["pass_time_diff_s_max"]["los"],
            "max elevation [deg]": m["max_elevation_diff_deg_max"],
        }
        ax.barh(list(items), list(items.values()), color="tab:blue")
        ax.set_xscale("log")
        ax.set_xlabel("|ours - Skyfield| (log)")
        ax.grid(True, axis="x", alpha=0.3)
        _title(
            ax,
            f"SGP4/pass check vs Skyfield ({m['passes']['ours']} vs {m['passes']['skyfield']} passes)",
            m["label"],
        )
        c.save(
            fig, "w1_validation.png", "Week 1 acceptance check: our SGP4 and pass predictor against Skyfield."
        )


# ----------------------------------------------------------------------------- week 2
def week2(c: _Ctx) -> None:
    c.copy(
        "week02_static_sop",
        "horizontal_errors.png",
        "w2_sop_errors.png",
        "Orbcomm-only static batch LS: Monte Carlo horizontal errors with the CRLB ellipse.",
    )
    c.copy(
        "week02_static_sop",
        "nees.png",
        "w2_sop_nees.png",
        "Orbcomm-only: position NEES histogram against χ²(3).",
    )
    c.copy(
        "week02_static_gnss_orbcomm",
        "horizontal_errors.png",
        "w2_gnss_errors.png",
        "GPS + Orbcomm static batch LS: errors with the CRLB ellipse.",
    )
    runs = {"Orbcomm only": "week02_static_sop", "GPS + Orbcomm": "week02_static_gnss_orbcomm"}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (lab, run) in zip(axs, runs.items(), strict=True):
        m = c.metrics(run)
        if not m:
            continue
        x = np.arange(3)
        ax.bar(x - 0.2, m["mc_rms_enu_m"], 0.4, label="MC RMS")
        ax.bar(x + 0.2, m["crlb_sigma_enu_m"], 0.4, label="CRLB σ")
        ax.set_xticks(x, ["E", "N", "U"])
        ax.set_yscale("log")
        ax.set_ylabel("[m]")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        _title(ax, f"{lab}: RMS vs CRLB ({m['n_converged']}/{m['n_runs']} runs)", m["label"])
    c.save(fig, "w2_rms_vs_crlb.png", "Monte Carlo RMS error against the Cramér-Rao bound per axis.")
    names, t, (_, la) = _orbcomm_tracks(c.root, "2026-12-16T06:00:00Z", 6.0, 10.0)
    el = np.degrees(la.elevation_rad)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, n in enumerate(names):
        m_ = el[i] >= 10
        if m_.any():
            ax.plot(
                t / 3600,
                np.where(m_, -137.5e6 / 299792458.0 * la.range_rate_mps[i], np.nan),
                lw=1.2,
                label=n.replace("ORBCOMM ", ""),
            )
    ax.set_xlabel("Hours after 06:00 UTC")
    ax.set_ylabel("Doppler [Hz]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6, ncol=4)
    _title(ax, "Doppler curves used by static_sop (above 10°)", "SIMULATED")
    c.save(
        fig,
        "w2_doppler_curves.png",
        "Noise-free Doppler curves of the static_sop scenario (the batch LS input before noise).",
    )


# ----------------------------------------------------------------------------- week 3
def week3(c: _Ctx) -> None:
    for a in ("vdipole_137", "qfh_137", "turnstile_137", "patch_iridium_fr4", "patch_iridium_ro4003c"):
        c.copy(
            f"week03_antenna_{a}",
            "summary.png",
            f"w3_antenna_{a}.png",
            f"{a}: EM-simulated S11, pattern cuts and axial ratio.",
        )
    c.copy(
        "week03_antenna_compare_orbcomm",
        "elevation_cuts.png",
        "w3_elevation_cuts.png",
        "RHCP gain vs elevation of the three VHF antennas.",
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, ax in (
        ("vdipole_137", axs[0]),
        ("qfh_137", axs[0]),
        ("turnstile_137", axs[0]),
        ("patch_iridium_fr4", axs[1]),
        ("patch_iridium_ro4003c", axs[1]),
    ):
        d = c.run(f"week03_antenna_{a}")
        if d is None or not (d / "s11.csv").exists():
            continue
        rows = list(csv.DictReader((d / "s11.csv").open(encoding="utf-8")))
        f = np.array([float(r["freq_hz"]) for r in rows]) / 1e6
        s = np.array([float(r["s11_db"]) for r in rows])
        ax.plot(f, s, label=a)
    axs[0].axvspan(137.0, 138.0, color="0.85", label="Orbcomm 137-138 MHz")
    axs[1].axvspan(1616.0, 1626.5, color="0.85", label="Iridium 1616-1626.5 MHz")
    for ax in axs:
        ax.axhline(-10, color="k", lw=0.6, ls="--")
        ax.set_xlabel("Frequency [MHz]")
        ax.set_ylabel("S11 [dB]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    _title(axs[0], "VHF antennas (NEC2)", "SIMULATED")
    _title(axs[1], "Iridium patches (cavity model)", "SIMULATED")
    c.save(fig, "w3_s11.png", "Simulated S11 of every antenna design against its band.")
    _week3_tracking(c)
    _week3_spectrogram(c)


def _week3_tracking(c: _Ctx) -> None:
    from leo_pnt.core.time import TimeTag

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ok = False
    for tag, run in (
        ("EIRP nominal", "week03_orbcomm_synthetic_eirp0"),
        ("EIRP -30 dB", "week03_orbcomm_synthetic_eirpm30"),
    ):
        d = c.run(run)
        truth_name = "orbcomm_synth_eirp0" if tag == "EIRP nominal" else "orbcomm_synth_eirp-30"
        tf = c.root / "data" / "synthetic" / f"{truth_name}.truth.json"
        if d is None or not tf.exists():
            c.notes.append(f"tracking-error figure: needs `{run}` and git-ignored `{tf.name}`")
            continue
        truth = json.loads(tf.read_text(encoding="utf-8"))
        t0 = TimeTag.from_iso(truth["start_utc"])
        obs = _read_doppler_rows(d / "observations.csv", t0)
        for e in truth["emitters"]:
            ref = truth["center_hz"] + e["offset_hz"]
            sel = np.abs(obs["carrier_hz"] - round(ref / 1e3) * 1e3) < 1.0
            if not sel.any():
                continue
            ts = obs["t_s"][sel]
            f_rx = obs["carrier_hz"][sel] + obs["value"][sel]
            f_true = e["f_tx_hz"] + np.interp(ts, e["t_s"], e["doppler_hz"])
            sig = obs["sigma"][sel]
            lbl = f"{tag}, {e['sat_id'].replace('ORBCOMM ', '')}"
            axs[0].plot(ts, f_true - e["f_tx_hz"], lw=1, label=f"{lbl} truth")
            axs[0].plot(ts, f_rx - e["f_tx_hz"], ".", ms=2, label=f"{lbl} tracked")
            axs[1].plot(ts, f_rx - f_true, ".", ms=2, label=f"{lbl} (median σ {np.median(sig):.3f} Hz)")
            ok = True
    if not ok:
        plt.close(fig)
        return
    axs[0].set_ylabel("Doppler [Hz]")
    axs[1].set_ylabel("Tracked - true [Hz]")
    axs[1].set_xlabel("Time since recording start [s]")
    for a in axs:
        a.grid(True, alpha=0.3)
        a.legend(fontsize=6, markerscale=4)
    _title(axs[0], "Orbcomm front end on synthetic IQ: tracked vs true Doppler", "SIMULATED")
    c.save(
        fig,
        "w3_tracking.png",
        "Carrier tracking on synthetic IQ: tracked vs true Doppler and the error "
        "(the weak channel at -30 dB never locked).",
    )


def _read_doppler_rows(path: Path, t0: Any) -> dict[str, F64]:
    """DOPPLER rows of an observations CSV in either the Week 3 or the lossless (Week 4+) format."""
    from leo_pnt.core.time import TimeTag

    t, v, s, f = [], [], [], []
    for r in csv.DictReader(path.open(newline="", encoding="utf-8")):
        if r["kind"] != "DOPPLER":
            continue
        t.append(TimeTag.from_iso(r["t_rx_utc"]).seconds_since(t0))
        v.append(float(r["value"]))
        s.append(float(r["sigma"]))
        f.append(float(r["carrier_hz"]))
    return {"t_s": np.array(t), "value": np.array(v), "sigma": np.array(s), "carrier_hz": np.array(f)}


def _week3_spectrogram(c: _Ctx) -> None:
    from scipy.signal import spectrogram

    from leo_pnt.sdr.sigmf_io import iter_sigmf, read_sigmf_info

    meta = c.root / "data" / "synthetic" / "orbcomm_synth_eirp0.sigmf-meta"
    if not meta.exists():
        c.notes.append(
            "spectrogram: needs git-ignored `data/synthetic/orbcomm_synth_eirp0` (`leo-pnt iq synth`)"
        )
        return
    info = read_sigmf_info(meta)
    n_want = int(info.sample_rate_hz * 20.0)
    chunks = []
    got = 0
    for _, ch in iter_sigmf(meta, chunk_s=1.0):
        chunks.append(ch)
        got += ch.size
        if got >= n_want:
            break
    x = np.concatenate(chunks)[:n_want]
    f, t, s = spectrogram(x, fs=info.sample_rate_hz, nperseg=8192, noverlap=0, return_onesided=False)
    f = np.fft.fftshift(f)
    s = np.fft.fftshift(s, axes=0)
    k = 8  # average 8 bins (~300 Hz) so the PNG stays small
    f = f[: f.size // k * k].reshape(-1, k).mean(axis=1)
    s = s[: s.shape[0] // k * k].reshape(-1, k, s.shape[1]).mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.pcolormesh(
        t,
        f / 1e3,
        10 * np.log10(s + 1e-20),
        shading="auto",
        cmap="viridis",
        vmin=np.percentile(10 * np.log10(s + 1e-20), 5),
    )
    fig.colorbar(im, ax=ax, label="PSD [dB/Hz, arb.]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Offset from 137.5 MHz [kHz]")
    _title(ax, "Synthetic Orbcomm IQ, first 20 s (2 emitters, synthetic channel plan)", "SIMULATED")
    c.save(
        fig,
        "w3_spectrogram.png",
        "Spectrogram of the synthetic recording the front end was tested on.",
        dpi=70,
    )


# ----------------------------------------------------------------------------- week 4
def week4(c: _Ctx) -> None:
    c.copy(
        "week04_fix_synthetic_all",
        "grid_cost.png",
        "w4_grid_cost_all.png",
        "Grid-search cost around the prior, all 5 satellites.",
    )
    c.copy(
        "week04_fix_synthetic_fm113",
        "grid_cost.png",
        "w4_grid_cost_fm113.png",
        "Grid-search cost from a single pass (FM113).",
    )
    c.copy(
        "week04_fix_synthetic_all",
        "doppler_residuals.png",
        "w4_residuals.png",
        "Post-fit Doppler residuals per satellite.",
    )
    m = c.metrics("week04_fix_synthetic_all")
    if m:
        a = m["assignments"]
        lab = [
            f"{x['track_id'].split(':')[1]} kHz\n→ {(x['sat_id'] or 'none').replace('ORBCOMM ', '')}"
            for x in a
        ]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        axs[0].bar(lab, [x["cost_hz"] for x in a], color="tab:blue")
        axs[0].axhline(50, color="r", lw=0.8, ls="--", label="gate 50 Hz")
        axs[0].set_ylabel("Fit RMS [Hz]")
        axs[0].set_yscale("log")
        axs[0].legend(fontsize=8)
        margins = [x["margin"] if math.isfinite(x["margin"]) else np.nan for x in a]
        axs[1].bar(lab, margins, color="tab:green")
        axs[1].set_ylabel("Margin to 2nd best [Hz] (blank = no competitor)")
        for ax in axs:
            ax.tick_params(axis="x", labelsize=7)
            ax.grid(True, axis="y", alpha=0.3)
        _title(axs[0], "Track → satellite association cost", m["label"])
        _title(axs[1], "Association margin", m["label"])
        c.save(
            fig,
            "w4_association.png",
            "Hungarian association of carrier tracks to TLE satellites: fit cost and margin.",
        )
    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels, vals, colors = [], [], []
    for run, tag in (("week04_fix_synthetic_all", "5 sats"), ("week04_fix_synthetic_fm113", "FM113 only")):
        mm = c.metrics(run)
        if not mm:
            continue
        for k, s in enumerate(mm["solutions_vs_truth"]):
            labels.append(f"{tag}: {s['from']}")
            vals.append(s["horizontal_error_m"])
            colors.append("tab:green" if k == 0 else "tab:red")
    ax.barh(labels, vals, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel("Horizontal error of the converged solution [m] (green = chosen)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(True, axis="x", alpha=0.3)
    _title(ax, "Distinct solutions and the mirror ambiguity", "SIMULATED")
    c.save(
        fig,
        "w4_mirror.png",
        "Every distinct batch-LS solution and its error: the mirror solution is rejected by χ².",
    )


# ----------------------------------------------------------------------------- week 5
def week5(c: _Ctx) -> None:
    for run, tag in (
        ("week05_ekf_orbcomm_static", "orbcomm_tcxo"),
        ("week05_ekf_gnss_orbcomm_tight", "tight"),
    ):
        c.copy(
            run,
            "ekf_error_sigma.png",
            f"w5_error_sigma_{tag}.png",
            f"{run}: Monte Carlo RMS error vs filter 1σ, with the batch LS RMS.",
        )
        c.copy(run, "nees.png", f"w5_nees_{tag}.png", f"{run}: mean NEES with the 95% band.")
    runs = {
        "Orbcomm TCXO": "week05_ekf_orbcomm_static",
        "Orbcomm OCXO": "week05_ekf_orbcomm_static_ocxo",
        "OCXO seed 11": "week05_ekf_orbcomm_static_ocxo_seed11",
        "OCXO seed 12": "week05_ekf_orbcomm_static_ocxo_seed12",
        "GPS+Orbcomm tight": "week05_ekf_gnss_orbcomm_tight",
    }
    ms = c.metrics_map(runs)
    if not ms:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(ms))
    for j, (est, col) in enumerate((("ekf", "tab:blue"), ("rts", "tab:orange"), ("batch_ls", "tab:red"))):
        axs[0].bar(
            x + (j - 1) * 0.27,
            [m["final_horizontal_error_m"][est]["rms"] for m in ms.values()],
            0.27,
            label=est,
            color=col,
        )
    axs[0].set_xticks(x, list(ms), fontsize=7, rotation=15)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("Final horizontal RMS [m]")
    axs[0].legend(fontsize=8)
    _title(axs[0], "EKF vs RTS vs batch LS (100 runs each)", "SIMULATED")
    axs[1].bar(x - 0.27, [m["nees"]["ekf_time_avg_over_dof"] for m in ms.values()], 0.27, label="EKF NEES/n")
    axs[1].bar(x, [m["nees"]["rts_time_avg_over_dof"] for m in ms.values()], 0.27, label="RTS NEES/n")
    axs[1].bar(x + 0.27, [m["nis"]["total_over_dof"] for m in ms.values()], 0.27, label="NIS/dof")
    axs[1].axhline(1.0, color="k", lw=0.8)
    axs[1].set_xticks(x, list(ms), fontsize=7, rotation=15)
    axs[1].set_ylim(0, 1.5)
    axs[1].legend(fontsize=8)
    _title(axs[1], "Consistency (1.0 = statistically consistent)", "SIMULATED")
    for ax in axs:
        ax.grid(True, axis="y", alpha=0.3)
    c.save(
        fig,
        "w5_compare.png",
        "Final accuracy of EKF, RTS and constant-drift batch LS, and NEES/NIS consistency per scenario.",
    )


# ----------------------------------------------------------------------------- week 6
def week6(c: _Ctx) -> None:
    variants = {
        "a: v1 (no models)": "week06_ekf_v2_ablation_a",
        "b: + iono model": "week06_ekf_v2_ablation_b",
        "c: + orbit states": "week06_ekf_v2_ablation_c",
        "d: orbit + iono + scale": "week06_ekf_v2_ablation_d",
    }
    ms = c.metrics_map(variants)
    ref = c.metrics("week05_ekf_orbcomm_static")
    if ms:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        names = list(ms)
        rms = [m["final_horizontal_error_m"]["ekf"]["rms"] for m in ms.values()]
        sig = [float(np.hypot(*m["final_mean_sigma_enu_m"]["ekf"][:2])) for m in ms.values()]
        x = np.arange(len(names))
        axs[0].bar(x - 0.2, rms, 0.4, label="MC horizontal RMS")
        axs[0].bar(x + 0.2, sig, 0.4, label="filter horizontal σ")
        if ref:
            axs[0].axhline(
                ref["final_horizontal_error_m"]["ekf"]["rms"],
                color="k",
                ls="--",
                lw=0.8,
                label="Week 5: no orbit/iono errors",
            )
        axs[0].set_xticks(x, names, fontsize=7, rotation=12)
        axs[0].set_ylabel("[m]")
        axs[0].set_yscale("log")
        axs[0].legend(fontsize=7)
        _title(axs[0], "Ablation: truth has TLE orbit error + ionosphere", "SIMULATED")
        axs[1].bar(
            x - 0.2,
            [m["nees"]["ekf_time_avg_over_dof"] for m in ms.values()],
            0.4,
            label="NEES/n (all states)",
        )
        axs[1].bar(x + 0.2, [m["nis"]["total_over_dof"] for m in ms.values()], 0.4, label="NIS/dof")
        axs[1].axhline(1.0, color="k", lw=0.8)
        axs[1].set_yscale("log")
        axs[1].set_xticks(x, names, fontsize=7, rotation=12)
        axs[1].legend(fontsize=7)
        _title(axs[1], "Consistency (1.0 = honest covariance)", "SIMULATED")
        for ax in axs:
            ax.grid(True, axis="y", alpha=0.3)
        c.save(
            fig,
            "w6_ablation.png",
            "Gain from modelling orbit error and the ionosphere: accuracy and honesty of the covariance.",
        )
    ages = {
        0.0: "week06_ekf_v2_tle_age_0d",
        1.0: "week06_ekf_v2_ablation_d",
        3.0: "week06_ekf_v2_tle_age_3d",
        7.0: "week06_ekf_v2_tle_age_7d",
    }
    am = c.metrics_map(ages)
    if len(am) >= 2:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        a_ = np.array(list(am))
        ax.plot(
            a_,
            [m["final_horizontal_error_m"]["ekf"]["rms"] for m in am.values()],
            "o-",
            label="MC horizontal RMS",
        )
        ax.plot(
            a_,
            [float(np.hypot(*m["final_mean_sigma_enu_m"]["ekf"][:2])) for m in am.values()],
            "s--",
            label="filter horizontal σ",
        )
        ax.set_xlabel("TLE age [days] (prior from the assumed TLE-age model)")
        ax.set_ylabel("[m]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        _title(ax, "EKF v2 accuracy vs TLE age", "SIMULATED")
        c.save(
            fig,
            "w6_tle_age.png",
            "Static Orbcomm accuracy of EKF v2 as the TLE ages (orbit-error prior grows in-track).",
        )
    _week6_models(c)
    c.copy(
        "week06_ekf_v2_ablation_d",
        "ekf_error_sigma.png",
        "w6_error_sigma_d.png",
        "EKF v2 (variant d): RMS error vs filter σ over time.",
    )


def _week6_models(c: _Ctx) -> None:
    from leo_pnt.channel.ionosphere import IonoModel
    from leo_pnt.core.config import load_site
    from leo_pnt.core.frames import geodetic_to_ecef
    from leo_pnt.orbits.orbit_error import TleAgeErrorModel, cw_stm, ric_basis

    names, t, (prop, la) = _orbcomm_tracks(c.root, "2026-12-16T06:00:00Z", 6.0, 10.0)
    el = np.degrees(la.elevation_rad)
    i = int(np.argmax(np.max(el, axis=1)))
    # the single contiguous pass around the highest elevation
    k = int(np.argmax(el[i]))
    lo_ = k
    while lo_ > 0 and el[i, lo_ - 1] >= 10.0:
        lo_ -= 1
    hi_ = k
    while hi_ < el.shape[1] - 1 and el[i, hi_ + 1] >= 10.0:
        hi_ += 1
    vis = np.zeros(el.shape[1], dtype=bool)
    vis[lo_ : hi_ + 1] = True
    site = load_site(c.root / "configs/site.yaml").geodetic()
    r_rx = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    im = IonoModel()
    utc_h = 6.0 + t / 3600.0
    sp, sv = prop.pos_m[i], prop.vel_mps[i]
    _, rate137 = im.delay_and_rate(
        sp, sv, np.broadcast_to(r_rx, sp.shape), utc_h, site.lon_rad, np.full(t.size, 137.5e6)
    )
    _, rate1621 = im.delay_and_rate(
        sp, sv, np.broadcast_to(r_rx, sp.shape), utc_h, site.lon_rad, np.full(t.size, 1621.0e6)
    )
    stec = im.stec_tecu(sp, np.broadcast_to(r_rx, sp.shape), utc_h, site.lon_rad)
    tt = (t[vis] - t[vis][0]) / 60
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    axs[0].plot(tt, stec[vis])
    axs[0].set_ylabel("Slant TEC [TECU]")
    axs[1].plot(tt, 137.5e6 / 299792458.0 * rate137[vis], label="137.5 MHz (Orbcomm)")
    axs[1].plot(tt, 1621e6 / 299792458.0 * rate1621[vis], label="1621 MHz (Iridium)")
    axs[1].axhline(0.5, color="k", ls=":", lw=0.8, label="±0.5 Hz Orbcomm noise σ")
    axs[1].axhline(-0.5, color="k", ls=":", lw=0.8)
    axs[1].set_ylabel("Iono Doppler term [Hz]")
    axs[1].set_xlabel(f"Minutes into the highest pass ({names[i]}, max el {np.max(el[i]):.0f}°)")
    for a in axs:
        a.grid(True, alpha=0.3)
    axs[1].legend(fontsize=7)
    _title(axs[0], "Ionosphere model on one pass (diurnal thin-shell model, 25 TECU day peak)", "SIMULATED")
    c.save(
        fig,
        "w6_iono_effect.png",
        "Ionosphere slant TEC and Doppler error over one pass: comparable to the measurement noise "
        "at VHF, ~140× smaller at L-band.",
    )

    _q, n = ric_basis(sp[:1], sv[:1])
    nn = float(n[0])
    om = TleAgeErrorModel()
    rng = np.random.default_rng(0)
    tt6 = np.linspace(0, 6 * 3600, 361)
    fig, axs = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
    for age, col in ((1.0, "tab:blue"), (7.0, "tab:red")):
        p0 = om.prior_cov(nn, age)
        for k in range(3):
            dx0 = rng.multivariate_normal(np.zeros(6), p0)
            traj = np.array([cw_stm(nn, float(s)) @ dx0 for s in tt6])
            for j, ax in enumerate(axs):
                ax.plot(
                    tt6 / 3600,
                    traj[:, j] / 1e3,
                    color=col,
                    lw=0.8,
                    alpha=0.8,
                    label=f"{age:.0f}-day TLE" if (k == 0 and j == 0) else None,
                )
        sig = np.array(
            [np.sqrt(np.diag(cw_stm(nn, float(s)) @ p0 @ cw_stm(nn, float(s)).T))[:3] for s in tt6]
        )
        for j, ax in enumerate(axs):
            ax.plot(tt6 / 3600, sig[:, j] / 1e3, color=col, ls="--", lw=1)
            ax.plot(tt6 / 3600, -sig[:, j] / 1e3, color=col, ls="--", lw=1)
    for ax, nm in zip(axs, ("Radial", "In-track", "Cross-track"), strict=True):
        ax.set_ylabel(f"{nm} [km]")
        ax.grid(True, alpha=0.3)
    axs[0].legend(fontsize=7)
    axs[-1].set_xlabel("Hours")
    _title(
        axs[0],
        "TLE orbit error in RIC: 3 draws from the prior per age, CW-propagated (dashed ±1σ)",
        "SIMULATED",
    )
    c.save(
        fig,
        "w6_orbit_error_ric.png",
        "Orbit-error states: random draws from the assumed TLE-age prior propagated with "
        "Clohessy-Wiltshire dynamics.",
    )


# ----------------------------------------------------------------------------- week 7
def week7(c: _Ctx) -> None:
    m = c.metrics("week07_meteor_tracking")
    if m:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for sat in sorted({x["sat_id"] for x in m["cases"]}):
            cs = [x for x in m["cases"] if x["sat_id"] == sat]
            cn0 = [x["true_cn0_dbhz_mean"] for x in cs]
            rms = [x["doppler_err_rms_hz"] if x["doppler_err_rms_hz"] is not None else np.nan for x in cs]
            sig = [x["median_sigma_freq_hz"] if x["median_sigma_freq_hz"] is not None else np.nan for x in cs]
            ln = axs[0].semilogy(cn0, rms, "o-", label=f"{sat}: error RMS vs truth")
            axs[0].semilogy(cn0, sig, "s--", color=ln[0].get_color(), label=f"{sat}: tracker σ")
            axs[1].plot(cn0, [x["lock_fraction"] for x in cs], "o-", label=sat)
        axs[0].axhline(0.5, color="k", ls=":", lw=0.8, label="0.5 Hz used in the fusion runs")
        axs[0].set_xlabel("True C/N0 [dB-Hz]")
        axs[0].set_ylabel("Doppler error [Hz]")
        axs[0].legend(fontsize=7)
        axs[1].set_xlabel("True C/N0 [dB-Hz]")
        axs[1].set_ylabel("Lock fraction")
        axs[1].legend(fontsize=7)
        for ax in axs:
            ax.grid(True, alpha=0.3)
        _title(axs[0], "Meteor LRPT 4th-power carrier tracking on synthetic QPSK", m["label"])
        _title(axs[1], "Lock vs C/N0 (EIRP stepped down from the assumed value)", m["label"])
        c.save(fig, "w7_meteor_tracking.png", "Meteor QPSK carrier tracking: error and lock against C/N0.")
        best = [x for x in m["cases"] if x["eirp_offset_db"] == 0 and x.get("t_s")]
        if best:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            for x in best:
                ax.plot(x["t_s"], x["err_hz"], ".", ms=3, label=f"{x['sat_id']} error")
                ax.plot(x["t_s"], x["sigma_hz"], "-", lw=1, label=f"{x['sat_id']} tracker σ")
            ax.set_xlabel("Time [s]")
            ax.set_ylabel("Tracked - true Doppler [Hz]")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
            _title(ax, "Meteor tracking error over 20 s at the assumed EIRP", m["label"])
            c.save(fig, "w7_meteor_error_time.png", "Meteor tracking error and tracker σ over time.")

    runs = {
        "Orbcomm only (Week 6 d)": "week06_ekf_v2_ablation_d",
        "+ Meteor, shared LO": "week07_ekf_v2_orbcomm_meteor",
        "+ Meteor, separate LO": "week07_ekf_v2_orbcomm_meteor_sep_lo",
    }
    ms = c.metrics_map(runs)
    if ms:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        x = np.arange(len(ms))
        axs[0].bar(
            x - 0.2,
            [v["final_horizontal_error_m"]["ekf"]["rms"] for v in ms.values()],
            0.4,
            label="MC horizontal RMS",
        )
        axs[0].bar(
            x + 0.2,
            [float(np.hypot(*v["final_mean_sigma_enu_m"]["ekf"][:2])) for v in ms.values()],
            0.4,
            label="filter horizontal σ",
        )
        axs[0].set_xticks(x, list(ms), fontsize=7)
        axs[0].set_ylabel("[m]")
        axs[0].legend(fontsize=7)
        _title(axs[0], "Final accuracy after 6 h (50 runs, same truth errors)", "SIMULATED")
        axs[1].bar(x - 0.2, [v["nees"]["ekf_time_avg_over_dof"] for v in ms.values()], 0.4, label="NEES/n")
        axs[1].bar(x + 0.2, [v["nis"]["total_over_dof"] for v in ms.values()], 0.4, label="NIS/dof")
        axs[1].axhline(1.0, color="k", lw=0.8)
        axs[1].set_xticks(x, list(ms), fontsize=7)
        axs[1].legend(fontsize=7)
        _title(axs[1], "Consistency", "SIMULATED")
        for ax in axs:
            ax.grid(True, axis="y", alpha=0.3)
        c.save(fig, "w7_fusion.png", "Orbcomm-only vs Orbcomm + Meteor (one SDR or two SDRs).")
    c.copy(
        "week07_ekf_v2_orbcomm_meteor",
        "ekf_error_sigma.png",
        "w7_error_sigma_fusion.png",
        "Orbcomm + Meteor (shared LO): RMS error vs filter σ over time.",
    )
    _week7_sky(c)


def _week7_sky(c: _Ctx) -> None:
    from leo_pnt.channel.geometry import look_angles
    from leo_pnt.core.config import load_site
    from leo_pnt.core.time import TimeTag, UtcGrid
    from leo_pnt.orbits.sgp4_prop import propagate_itrs
    from leo_pnt.orbits.tle import load_tle_file

    lab = "SIMULATED: SGP4 prediction from real published TLEs, Greenwich test site"
    recs = load_tle_file(c.root / "tests/fixtures/orbcomm_2026-12-16.tle") + load_tle_file(
        c.root / "tests/fixtures/meteor_2026-12-16.tle"
    )
    site = load_site(c.root / "configs/site.yaml").geodetic()
    grid = UtcGrid.build(TimeTag.from_iso("2026-12-16T06:00:00Z"), 6 * 3600.0, 10.0)
    prop = propagate_itrs(recs, grid)
    la = look_angles(prop.pos_m, prop.vel_mps, site)
    el = np.degrees(la.elevation_rad)
    t = grid.offsets_s() / 3600
    met = np.array(["METEOR" in r.name for r in recs])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.fill_between(
        t,
        np.sum(el >= 10, axis=0),
        step="mid",
        alpha=0.4,
        color="tab:orange",
        label="Orbcomm + Meteor N2-3/N2-4",
    )
    ax.step(t, np.sum(el[~met] >= 10, axis=0), where="mid", color="tab:blue", lw=1.2, label="Orbcomm only")
    ax.set_xlabel("Hours after 06:00 UTC")
    ax.set_ylabel("Satellites above 10°")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _title(ax, "Visible VHF satellites over the 6 h fusion scenario", lab)
    c.save(fig, "w7_visibility.png", "How many VHF satellites are in view: Meteor fills some Orbcomm gaps.")


# ----------------------------------------------------------------------------- week 8
def week8(c: _Ctx) -> None:
    runs = {
        "no fault, FDE": "week08_ekf_v2_om_fde_nofault",
        "mid-pass step, FDE": "week08_ekf_v2_om_fde_step",
        "mid-pass step, no FDE": "week08_ekf_v2_om_nofde_step",
        "whole-pass step, FDE": "week08_ekf_v2_om_fde_step_wholepass",
        "slow ramp, FDE": "week08_ekf_v2_om_fde_ramp",
    }
    ms = c.metrics_map(runs)
    if ms:
        names = list(ms)
        x = np.arange(len(names))
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        peak = [
            v["fault_window_peak_horizontal_error_m"]["mean"]
            if v.get("fault_window_peak_horizontal_error_m")
            else np.nan
            for v in ms.values()
        ]
        axs[0].bar(x, peak, color="tab:red")
        axs[0].set_ylabel("Peak horizontal error in fault window [m] (mean of runs)")
        _title(axs[0], "Effect of the fault on the position", "SIMULATED")
        det = [
            (v["integrity"] or {}).get("detection_and_exclusion_rate") if v.get("integrity") else None
            for v in ms.values()
        ]
        fex = [
            (v["integrity"] or {}).get("false_exclusion_rate_fault_free_epochs")
            if v.get("integrity")
            else None
            for v in ms.values()
        ]
        axs[1].bar(x - 0.2, [np.nan if d is None else d for d in det], 0.4, label="fault epochs excluded")
        axs[1].bar(
            x + 0.2,
            [np.nan if d is None else d for d in fex],
            0.4,
            label="false exclusions (fault-free epochs)",
        )
        axs[1].set_ylim(0, 1)
        axs[1].legend(fontsize=7)
        _title(axs[1], "Fault detection and exclusion", "SIMULATED")
        hpl = [
            (v["integrity"] or {}).get("hpl_m", {}).get("median") if v.get("integrity") else None
            for v in ms.values()
        ]
        mi = [
            (v["integrity"] or {}).get("misleading_information_rate") if v.get("integrity") else None
            for v in ms.values()
        ]
        axs[2].bar(x, [np.nan if h is None else h for h in hpl], color="tab:green")
        for i, r in enumerate(mi):
            if r is not None:
                axs[2].text(i, (hpl[i] or 0) * 1.02, f"MI {100 * r:.2f}%", ha="center", fontsize=7)
        axs[2].set_ylabel("Median horizontal protection level [m]")
        _title(axs[2], "Protection level (MI = error > HPL)", "SIMULATED")
        for ax in axs:
            ax.set_xticks(x, names, fontsize=7, rotation=20)
            ax.grid(True, axis="y", alpha=0.3)
        c.save(
            fig,
            "w8_integrity.png",
            "Integrity runs: fault effect, detection/exclusion and protection levels.",
        )
    ref = c.metrics_map(
        {"Orbcomm + Meteor": "week08_ekf_v2_om_2h", "+ Iridium": "week08_ekf_v2_three_const_2h"}
    )
    if ref:
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(ref))
        ax.bar(
            x - 0.2,
            [v["final_horizontal_error_m"]["ekf"]["rms"] for v in ref.values()],
            0.4,
            label="MC horizontal RMS",
        )
        ax.bar(
            x + 0.2,
            [float(np.hypot(*v["final_mean_sigma_enu_m"]["ekf"][:2])) for v in ref.values()],
            0.4,
            label="filter horizontal σ",
        )
        for i, v in enumerate(ref.values()):
            top = max(
                v["final_horizontal_error_m"]["ekf"]["rms"],
                float(np.hypot(*v["final_mean_sigma_enu_m"]["ekf"][:2])),
            )
            ax.text(
                i, top * 1.03, f"NEES/n {v['nees']['ekf_time_avg_over_dof']:.2f}", ha="center", fontsize=8
            )
        ax.set_xticks(x, list(ref))
        ax.set_ylabel("Horizontal [m]")
        ax.legend(fontsize=7)
        ax.grid(True, axis="y", alpha=0.3)
        _title(ax, "Three-constellation fusion after 2 h (10 runs)", "SIMULATED")
        c.save(fig, "w8_three_const.png", "Adding Iridium to Orbcomm + Meteor (2 h, same truth error model).")
    c.copy(
        "week08_ekf_v2_three_const_2h",
        "ekf_error_sigma.png",
        "w8_error_sigma_three_const.png",
        "Orbcomm + Meteor + Iridium: RMS error vs filter σ over time.",
    )
    _week8_sky(c)


def _week8_sky(c: _Ctx) -> None:
    from leo_pnt.channel.geometry import look_angles
    from leo_pnt.core.config import load_site
    from leo_pnt.core.time import TimeTag, UtcGrid
    from leo_pnt.orbits.sgp4_prop import propagate_itrs
    from leo_pnt.orbits.tle import load_tle_file

    lab = "SIMULATED: SGP4 prediction from real published TLEs, Greenwich test site"
    fx = c.root / "tests/fixtures"
    vhf = load_tle_file(fx / "orbcomm_2026-12-16.tle") + load_tle_file(fx / "meteor_2026-12-16.tle")
    iri = load_tle_file(fx / "iridium_2026-12-16.tle")
    site = load_site(c.root / "configs/site.yaml").geodetic()
    grid = UtcGrid.build(TimeTag.from_iso("2026-12-16T06:00:00Z"), 2 * 3600.0, 10.0)
    t = grid.offsets_s() / 3600
    counts = []
    for recs in (vhf, iri):
        p = propagate_itrs(recs, grid)
        el = np.degrees(look_angles(p.pos_m, p.vel_mps, site).elevation_rad)
        counts.append(np.sum(el >= 10, axis=0))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.fill_between(
        t, counts[0] + counts[1], step="mid", alpha=0.35, color="tab:purple", label="VHF + Iridium"
    )
    ax.step(t, counts[0], where="mid", color="tab:blue", lw=1.2, label="Orbcomm + Meteor (VHF)")
    ax.set_xlabel("Hours after 06:00 UTC")
    ax.set_ylabel("Satellites above 10°")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _title(ax, "Visible satellites over the 2 h three-constellation scenario", lab)
    c.save(fig, "w8_visibility.png", "Iridium NEXT keeps several satellites in view between VHF passes.")


# ----------------------------------------------------------------------------- week 9
def week9(c: _Ctx) -> None:
    m = c.metrics("week09_trade_study")
    if m:
        sop = m["sop"]
        names = list(sop)
        x = np.arange(len(names))
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
        axs[0].bar(x, [v["global"]["mean_visible"] for v in sop.values()], color="tab:blue")
        axs[0].set_ylabel("Mean satellites above 10° (global)")
        _title(axs[0], "Existing constellations: how many in view", "SIMULATED: SGP4 from real TLEs")
        axs[1].bar(x - 0.2, [100 * v["global"]["p_ge1"] for v in sop.values()], 0.4, label="≥1 in view")
        axs[1].bar(x + 0.2, [100 * v["global"]["p_ge4"] for v in sop.values()], 0.4, label="≥4 in view")
        axs[1].set_ylabel("% of place-time (global, area-weighted)")
        axs[1].legend(fontsize=8)
        _title(axs[1], "Existing constellations: availability", "SIMULATED: SGP4 from real TLEs")
        for ax in axs:
            ax.set_xticks(x, names, fontsize=7, rotation=20)
            ax.grid(True, axis="y", alpha=0.3)
        c.save(
            fig,
            "w9_sop.png",
            "Signals of opportunity: satellites in view and availability (GPS as a reference).",
        )

        ds = m["designs"]
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        alts = sorted({d["altitude_km"] for d in ds})
        cmap = plt.get_cmap("viridis")
        for k, a in enumerate(alts):
            sel = [d for d in ds if d["altitude_km"] == a]
            col = cmap(k / max(1, len(alts) - 1))
            for ax, key in ((axs[0], "p_ge6"), (axs[1], "pdop_p95")):
                yv = [100 * d["global"][key] if key == "p_ge6" else min(d["global"][key], 30) for d in sel]
                ax.scatter(
                    [d["n_sats"] for d in sel],
                    yv,
                    color=col,
                    s=[60 if d["pareto"] else 18 for d in sel],
                    edgecolors=["k" if d["pareto"] else "none" for d in sel],
                    label=f"{a:g} km",
                )
        axs[0].set_ylabel("≥6 satellites in view [% global]")
        axs[1].set_ylabel("PDOP 95th percentile (30 = cap or unavailable)")
        axs[1].set_yscale("log")
        for ax in axs:
            ax.set_xlabel("Satellites")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, title="Altitude", title_fontsize=7)
        _title(axs[0], "Dedicated design screening (outlined = Pareto-optimal)", "SIMULATED: Walker + J2")
        _title(axs[1], "Geometry quality vs constellation size", "SIMULATED: Walker + J2")
        c.save(fig, "w9_designs.png", "Design screening: availability and PDOP against satellite count.")

        fin = m["finalists"]
        names = list(fin)
        x = np.arange(len(names))
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
        axs[0].bar(x - 0.2, [100 * v["global"]["p_ge6"] for v in fin.values()], 0.4, label="global")
        axs[0].bar(x + 0.2, [100 * v["lat70"]["p_ge6"] for v in fin.values()], 0.4, label="|lat| ≤ 70°")
        axs[0].set_ylim(80, 100.5)
        axs[0].set_ylabel("≥6 satellites in view [%]")
        axs[0].legend(fontsize=8)
        axs[1].bar(x - 0.2, [min(v["global"]["pdop_p95"], 30) for v in fin.values()], 0.4, label="PDOP 95%")
        axs[1].bar(x + 0.2, [v["global"]["pdop_median"] for v in fin.values()], 0.4, label="PDOP median")
        axs[1].set_ylabel("PDOP (global)")
        axs[1].legend(fontsize=8)
        for ax in axs:
            ax.set_xticks(x, names, fontsize=7, rotation=15)
            ax.grid(True, axis="y", alpha=0.3)
        lab = f"SIMULATED: {m['config']['final_days']:g} days, J2 precession"
        _title(axs[0], "Finalists: availability for FDE", lab)
        _title(axs[1], "Finalists: geometry", lab)
        c.save(fig, "w9_finalists.png", "Finalist constellations over 7 days.")
    o = c.metrics("week09_walker_vs_orekit")
    if o:
        fig, ax = plt.subplots(figsize=(9, 4))
        for shell, r in o["shells"].items():
            for s in r["sats"]:
                ax.plot(s["series_t_days"], s["series_total_km"], lw=1, label=f"{shell} {s['sat']}")
        ax.set_xlabel("Days from epoch")
        ax.set_ylabel("Position difference [km]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
        _title(ax, "Our Walker (two-body + J2 secular) vs Orekit numerical (10x10 gravity)", "SIMULATED")
        c.save(fig, "w9_orekit.png", "Walker vs Orekit: tens of km (< 0.4° of orbital arc) over 7 days.")


W10_MODES = {"GNSS only": "gnss", "LEO only": "leo", "Tight GNSS+LEO": "tight"}
W10_CASES = ["open", "urban", "jammed", "spoofed"]


def _w10(c: _Ctx, name: str) -> dict[str, Any] | None:
    d = c.run(f"week10_w10_{name}")
    if d is None or not (d / "metrics.json").exists():
        c.notes.append(f"missing run `week10_w10_{name}`")
        return None
    m: dict[str, Any] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    return m


def week10(c: _Ctx) -> None:
    lab = "SIMULATED: 20 Monte Carlo runs, 1 h, Greenwich test site"
    runs = {
        f"{v}_{k}": _w10(c, f"{v}_{k}")
        for v in W10_MODES.values()
        for k in W10_CASES
        if not (v == "leo" and k in ("jammed", "spoofed"))
    }
    runs = {k: v for k, v in runs.items() if v is not None}
    if runs:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        x = np.arange(len(W10_CASES))
        for i, (lbl, key) in enumerate(W10_MODES.items()):
            p50, p95 = [], []
            for case in W10_CASES:
                m = runs.get(f"{key}_{case}")
                pc = m["gnss_leo"]["h_err_percentiles_all_epochs_after_600s_m"] if m else None
                p50.append(pc["50"] if pc else np.nan)
                p95.append(pc["95"] if pc else np.nan)
            xi = x + (i - 1) * 0.27
            ax.bar(xi, p95, 0.25, color=f"C{i}", alpha=0.35)
            ax.bar(xi, p50, 0.25, color=f"C{i}", label=f"{lbl} (solid median, light 95th pct)")
            for xx, v in zip(xi, p95, strict=True):
                if np.isnan(v):
                    ax.text(xx, 1.2, "n/a", ha="center", fontsize=7)
        ax.set_yscale("log")
        ax.set_xticks(
            x, ["Open sky", "Urban canyon", "GNSS jammed\n(20-60 min)", "GNSS spoofed\n(from 20 min)"]
        )
        ax.set_ylabel("Horizontal error, all epochs after 10 min [m]")
        ax.grid(True, axis="y", which="both", alpha=0.3)
        ax.legend(fontsize=8)
        _title(ax, "GNSS-only vs LEO-only vs tight GNSS+LEO fusion", lab)
        c.save(
            fig,
            "w10_modes.png",
            "Horizontal error by mode and case. LEO-only has no jamming/spoofing case (those attack GNSS).",
        )

    def series(ax: Any, name: str, label: str, color: str) -> dict[str, Any] | None:
        m = _w10(c, name)
        if m is None:
            return None
        s = m["gnss_leo"]["series"]
        t = np.array(s["t_s"]) / 60
        ax.plot(t, s["h_err_p50_m"], color=color, label=f"{label} median")
        ax.fill_between(t, s["h_err_p50_m"], s["h_err_p95_m"], color=color, alpha=0.15)
        return m

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
    series(axs[0], "gnss_jammed", "GNSS only", "C0")
    series(axs[0], "tight_jammed", "Tight GNSS+LEO", "C2")
    series(axs[0], "leo_open", "LEO only (never had GNSS)", "C1")
    axs[0].axvspan(20, 60, color="red", alpha=0.07, label="GNSS jammed")
    axs[0].set_ylabel("Horizontal error [m] (median, band to 95th pct)")
    _title(axs[0], "Jamming: GNSS lost at 20 min", lab)
    series(axs[1], "gnss_spoofed", "GNSS only", "C0")
    series(axs[1], "tight_spoofed", "Tight, no monitor", "C3")
    mm = series(axs[1], "tight_spoofed_monitor", "Tight + GNSS/LEO monitor", "C2")
    axs[1].axvline(20, color="red", lw=0.8, ls="--", label="spoofing starts (1 m/s drag-off)")
    if mm is not None:
        al = mm["gnss_leo"].get("consistency_alarm", {})
        tta = al.get("time_to_alarm_s")
        if tta:
            axs[1].axvline(20 + tta["p50"] / 60, color="C2", lw=0.8, ls=":", label="median alarm time")
    _title(axs[1], "Spoofing: GNSS drags the solution away", lab)
    for ax in axs:
        ax.set_yscale("log")
        ax.set_xlabel("Minutes")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    c.save(
        fig,
        "w10_jam_spoof.png",
        "Holdover through a GNSS outage and spoofing detection by the GNSS/LEO monitor.",
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    series(ax, "gnss_urban", "GNSS only (40° mask)", "C0")
    series(ax, "leo_urban", "LEO only (25° mask)", "C1")
    series(ax, "tight_urban", "Tight GNSS+LEO", "C2")
    ax.set_yscale("log")
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Horizontal error [m]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    _title(ax, "Urban canyon: few satellites above the buildings", lab)
    c.save(fig, "w10_urban.png", "Urban canyon: horizontal error over time per mode.")
    _week10_nsga(c)
    _week10_antennas(c)


def _csv(d: Path, file: str) -> Any:
    return np.genfromtxt(d / file, delimiter=",", names=True)


def _week10_antennas(c: _Ctx) -> None:
    for run, file, cap in [
        (
            "week09_patch_iridium_nominal_400k",
            "w10_patch_iridium.png",
            "Iridium single-feed corner-cut patch (openEMS, converged run).",
        ),
        ("week10_patch_gnss_l1_nominal", "w10_patch_gnss_l1.png", "GNSS L1 RHCP patch (openEMS)."),
        (
            "week10_patch_globalstar_s_nominal",
            "w10_patch_globalstar_s.png",
            "Globalstar S-band LHCP patch (openEMS).",
        ),
        ("week10_patch_cband_nominal", "w10_patch_cband.png", "C-band 5010-5030 MHz patch (openEMS)."),
    ]:
        d = c.run(run)
        if d is not None and (d / "summary.png").exists():
            c.copy(run, "summary.png", file, cap + " [SIMULATED]")
        else:
            c.notes.append(f"missing run `{run}`")
    single = c.run("week09_patch_iridium_nominal_400k")
    dual = c.run("week10_patch_iridium_dual_nominal")
    if dual is not None and (dual / "s_params.csv").exists():
        sp = _csv(dual, "s_params.csv")
        pat = _csv(dual, "pattern_azmean.csv")
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
        f = sp["freq_hz"] / 1e6
        axs[0].plot(f, sp["s11_db"], label="feed A alone (S11)")
        axs[0].plot(f, sp["s22_db"], "--", label="feed B alone (S22)")
        axs[0].plot(f, sp["s21_db"], label="feed coupling (S21)")
        axs[0].plot(f, sp["hybrid_in_db"], label="hybrid input")
        if single is not None and (single / "s11.csv").exists():
            s1 = _csv(single, "s11.csv")
            n1 = s1.dtype.names
            axs[0].plot(s1[n1[0]] / 1e6, s1[n1[1]], "k:", lw=1, label="single-feed patch S11")
        axs[0].axvspan(1616, 1626.5, color="green", alpha=0.08, label="Iridium band")
        axs[0].axhline(-10, color="k", lw=0.5, ls="--")
        axs[0].set_xlabel("Frequency [MHz]")
        axs[0].set_ylabel("[dB]")
        axs[0].set_ylim(-50, 1)
        axs[0].legend(fontsize=7)
        _title(axs[0], "Match (50 Ω)", "SIMULATED: openEMS")
        for i, fr in enumerate(np.unique(pat["freq_hz"])):
            m = (pat["freq_hz"] == fr) & (pat["elevation_deg"] >= 0)
            axs[1].plot(
                pat["elevation_deg"][m], pat["g_rhcp_dbi"][m], color=f"C{i}", label=f"{fr / 1e6:.2f} MHz"
            )
            axs[2].plot(
                pat["elevation_deg"][m], pat["ar_db"][m], color=f"C{i}", label=f"dual, {fr / 1e6:.2f} MHz"
            )
        if single is not None and (single / "pattern_azmean.csv").exists():
            ps = _csv(single, "pattern_azmean.csv")
            for i, fr in enumerate(np.unique(ps["freq_hz"])):
                m = (ps["freq_hz"] == fr) & (ps["elevation_deg"] >= 0)
                axs[2].plot(
                    ps["elevation_deg"][m],
                    ps["ar_db"][m],
                    ":",
                    color=f"C{i}",
                    label=f"single, {fr / 1e6:.2f} MHz",
                )
        axs[1].set_xlabel("Elevation [deg]")
        axs[1].set_ylabel("RHCP realised gain, azimuth mean [dBi]")
        axs[1].legend(fontsize=7)
        _title(axs[1], "RHCP gain vs elevation", "SIMULATED: openEMS")
        axs[2].axhline(3, color="k", lw=0.5, ls="--")
        axs[2].set_xlabel("Elevation [deg]")
        axs[2].set_ylabel("Axial ratio, azimuth mean [dB]")
        axs[2].legend(fontsize=6, ncol=2)
        _title(axs[2], "Axial ratio: dual (solid) vs single feed (dotted)", "SIMULATED: openEMS")
        for ax in axs:
            ax.grid(True, alpha=0.3)
        c.save(
            fig,
            "w10_patch_iridium_dual.png",
            "Iridium dual-feed patch with an ideal 90° hybrid: match, RHCP gain and axial ratio "
            "against the single-feed patch.",
        )
    else:
        c.notes.append("missing run `week10_patch_iridium_dual_nominal`")
    keys = ("nominal", "side-0.1", "side+0.1", "eps-0.05", "eps+0.05", "trunc-0.2", "trunc+0.2")
    runs = {}
    for k in keys:
        name = "week09_patch_iridium_nominal_400k" if k == "nominal" else f"week10_patch_iridium_{k}"
        if c.run(name) is None:
            name = f"week09_patch_iridium_{k}"
        runs[k] = name
    tol = c.metrics_map(runs)
    if len(tol) > 1:
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, (k, m) in enumerate(tol.items()):
            fr = sorted(
                (float(key[:-3]), v["ar_zenith_db"])
                for key, v in m.items()
                if isinstance(v, dict) and "ar_zenith_db" in v
            )
            ax.plot([f for f, _ in fr], [a for _, a in fr], "o-", color=f"C{i}", label=k)
        ax.axhline(3, color="k", ls="--", lw=0.6)
        ax.set_xlabel("Frequency [MHz]")
        ax.set_ylabel("Axial ratio at zenith [dB]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        _title(ax, "Single-feed Iridium patch: build-tolerance sensitivity", "SIMULATED: openEMS")
        c.save(
            fig,
            "w10_patch_tolerance.png",
            "Axial ratio when the patch side, εr or corner cut is off by a small amount.",
        )


def _week10_nsga(c: _Ctx) -> None:
    s = c.metrics("week10_nsga2_design_search")
    if s is None:
        return
    ev = s["evaluated"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    n = np.array([m["n_sats"] for m in ev])
    p6 = np.array([m["global"]["p_ge6"] for m in ev])
    pd = np.array([min(m["global"]["pdop_p95"], 30.0) for m in ev])
    par = np.array([bool(m.get("pareto")) for m in ev])
    sc = axs[0].scatter(n[~par], p6[~par], c=pd[~par], cmap="viridis_r", vmin=2, vmax=10, s=14, alpha=0.5)
    axs[0].scatter(n[par], p6[par], c=pd[par], cmap="viridis_r", vmin=2, vmax=10, s=40, edgecolors="k")
    fig.colorbar(sc, ax=axs[0], label="PDOP 95th pct (capped at 30)")
    axs[0].set_xlabel("Satellites")
    axs[0].set_ylabel("Fraction of time/places with ≥ 6 in view")
    axs[0].set_ylim(0, 1.02)
    axs[0].grid(True, alpha=0.3)
    _title(
        axs[0],
        f"NSGA-II search: {len(ev)} designs (outlined = Pareto front)",
        f"SIMULATED: {s['grid_deg']:g}° grid, {s['hours']:g} h",
    )
    v = c.metrics("week10_nsga2_verify")
    if v is not None:
        items = sorted(v["designs"].items(), key=lambda kv: kv[1]["n_sats"])
        labels = [
            f"{lab}\n({d['n_sats']} sats)" + ("\nWeek 9 baseline" if lab == v["baseline"] else "")
            for lab, d in items
        ]
        x = np.arange(len(items))
        b1 = axs[1].bar(x - 0.2, [100 * d["global"]["p_ge6"] for _, d in items], 0.4, label="≥ 6 in view [%]")
        ax2 = axs[1].twinx()
        b2 = ax2.bar(
            x + 0.2, [d["global"]["pdop_p95"] for _, d in items], 0.4, color="C1", label="PDOP 95th pct"
        )
        ax2.set_ylim(0, 5.5)
        axs[1].set_xticks(x, labels, fontsize=7)
        axs[1].set_ylabel("≥ 6 in view [%]")
        ax2.set_ylabel("PDOP 95th pct")
        axs[1].legend([b1, b2], [b1.get_label(), b2.get_label()], fontsize=7, loc="upper center", ncol=2)
        axs[1].set_ylim(95, 100.6)
        _title(
            axs[1],
            "Winners vs baseline, re-checked",
            f"SIMULATED: {v['grid_deg']:g}° grid, {v['days']:g} days",
        )
    c.save(
        fig,
        "w10_nsga2.png",
        "Constellation design search (pymoo NSGA-II) and the re-check of the winners "
        "against the Week 9 baseline.",
    )


WEEKS: dict[int, Callable[[_Ctx], None]] = {
    1: week1,
    2: week2,
    3: week3,
    4: week4,
    5: week5,
    6: week6,
    7: week7,
    8: week8,
    9: week9,
    10: week10,
}


def embed(md: Path, figs: list[Figure], notes: list[str], week: int) -> None:
    lines = [
        "<!-- figures:begin -->",
        "## Figures",
        "",
        f"Regenerate with `leo-pnt report --week {week}`. Every figure is built from saved runs in "
        "`results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.",
        "",
    ]
    for f in figs:
        lines += [f"![{f.caption}](figures/WEEK_{week:02d}/{f.file})", "", f"*{f.caption}*", ""]
    if notes:
        lines += ["Skipped: " + "; ".join(notes), ""]
    lines.append("<!-- figures:end -->")
    block = "\n".join(lines)
    text = md.read_text(encoding="utf-8") if md.exists() else f"# Week {week}\n"
    if "<!-- figures:begin -->" in text:
        a = text.index("<!-- figures:begin -->")
        b = text.index("<!-- figures:end -->") + len("<!-- figures:end -->")
        text = text[:a] + block + text[b:]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    md.write_text(text, encoding="utf-8")


def build_week(week: int, root: Path) -> tuple[list[Figure], list[str]]:
    if week not in WEEKS:
        raise ValueError(f"no figure set for week {week}")
    ctx = _Ctx(root, week)
    WEEKS[week](ctx)
    embed(root / "docs" / "weekly" / f"WEEK_{week:02d}.md", ctx.figs, ctx.notes, week)
    return ctx.figs, ctx.notes
