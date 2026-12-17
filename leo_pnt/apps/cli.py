"""``leo-pnt`` command-line interface (typer)."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any, Literal

import typer

from leo_pnt.core.config import load_constellation, load_site
from leo_pnt.core.constants import C
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import PassInfo

app = typer.Typer(help="LEO-PNT: LEO signals-of-opportunity positioning toolkit.", no_args_is_help=True)
tle_app = typer.Typer(help="TLE download and cache.", no_args_is_help=True)
app.add_typer(tle_app, name="tle")


@app.callback()
def _main() -> None:
    """LEO-PNT command-line tools."""


@tle_app.command("update")
def tle_update(
    constellation: list[str] = typer.Option(["orbcomm"], "--constellation", "-c"),
    cache_dir: Path = typer.Option(Path("data/tle"), help="TLE cache directory (git-ignored)."),
    config_dir: Path = typer.Option(Path("configs")),
    force: bool = typer.Option(False, help="Download even if the cache is fresh."),
    max_age_hours: float = typer.Option(2.0, help="Reuse cache younger than this."),
) -> None:
    """Fetch and cache TLEs for the configured constellations from CelesTrak."""
    from leo_pnt.orbits.tle import TleCache, describe_ages

    cache = TleCache(cache_dir)
    now = TimeTag.now()
    for name in constellation:
        cfg = load_constellation(name, config_dir)
        if cfg.tle.group is None:
            raise typer.BadParameter(f"{name}: only CelesTrak GROUP sources are supported so far")
        entry = cache.get(cfg.tle.group, max_age_hours=max_age_hours, force=force, now=now)
        ages = describe_ages(entry.records, now)
        src = "cache" if entry.from_cache else "downloaded"
        typer.echo(
            f"{name}: {len(entry.records)} TLEs ({src}, fetched {entry.fetched_at.iso()}) -> "
            f"{entry.path}; epoch age {ages['min_days']:.2f}-{ages['max_days']:.2f} d"
        )


def _deg(x: float) -> float:
    return math.degrees(x)


def format_passes(passes: list[PassInfo], carrier_hz: float) -> str:
    out = io.StringIO()
    out.write(
        f"{'satellite':<16} {'NORAD':>6}  {'AOS (UTC)':<24} {'TCA (UTC)':<24} {'LOS (UTC)':<24} "
        f"{'dur[s]':>6} {'maxEl':>6} {'azAOS':>6} {'azLOS':>6} {'|fD|max[Hz]':>11} {'TLEage[d]':>9}\n"
    )
    for p in passes:
        fd = carrier_hz / C * p.max_abs_range_rate_mps
        out.write(
            f"{p.sat_id[:16]:<16} {p.norad_id:>6}  {p.aos.iso():<24} {p.tca.iso():<24} "
            f"{p.los.iso():<24} {p.duration_s:>6.0f} {_deg(p.max_elevation_rad):>6.1f} "
            f"{_deg(p.aos_azimuth_rad):>6.1f} {_deg(p.los_azimuth_rad):>6.1f} {fd:>11.0f} "
            f"{p.tle_age_days:>9.2f}\n"
        )
    return out.getvalue()


def _passes_csv(passes: list[PassInfo], carrier_hz: float) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "sat_id",
            "norad_id",
            "aos_utc",
            "tca_utc",
            "los_utc",
            "duration_s",
            "max_elevation_deg",
            "aos_azimuth_deg",
            "los_azimuth_deg",
            "max_abs_range_rate_mps",
            "max_abs_doppler_hz",
            "tle_age_days",
        ]
    )
    for p in passes:
        w.writerow(
            [
                p.sat_id,
                p.norad_id,
                p.aos.iso(),
                p.tca.iso(),
                p.los.iso(),
                f"{p.duration_s:.2f}",
                f"{_deg(p.max_elevation_rad):.4f}",
                f"{_deg(p.aos_azimuth_rad):.3f}",
                f"{_deg(p.los_azimuth_rad):.3f}",
                f"{p.max_abs_range_rate_mps:.3f}",
                f"{carrier_hz / C * p.max_abs_range_rate_mps:.1f}",
                f"{p.tle_age_days:.4f}",
            ]
        )
    return out.getvalue()


@app.command("passes")
def passes_cmd(
    site: Path = typer.Option(Path("configs/site.yaml"), help="Site YAML."),
    constellation: str = typer.Option("orbcomm", "--constellation", "-c"),
    hours: float = typer.Option(24.0, help="Prediction window length [h]."),
    start: str | None = typer.Option(None, help="Window start, ISO-8601 UTC (default: now)."),
    tle_file: Path | None = typer.Option(None, help="Use this TLE file instead of the cache."),
    cache_dir: Path = typer.Option(Path("data/tle")),
    config_dir: Path = typer.Option(Path("configs")),
    min_elevation: float | None = typer.Option(None, help="Mask [deg]; default from site YAML."),
    step: float = typer.Option(20.0, help="Coarse search step [s]."),
    save: str | None = typer.Option(None, help="Save run to results/<date>_<SAVE>/."),
) -> None:
    """Predict passes (AOS/TCA/LOS, max elevation, max Doppler) for a site."""
    from leo_pnt.apps.results import run_dir, write_run
    from leo_pnt.channel.geometry import predict_passes
    from leo_pnt.orbits.tle import TleCache, describe_ages, filter_records, load_tle_file

    site_cfg = load_site(site)
    cfg = load_constellation(constellation, config_dir)
    t0 = TimeTag.from_iso(start) if start else TimeTag.now()

    tle_meta: dict[str, Any]
    if tle_file is not None:
        records = load_tle_file(tle_file)
        tle_meta = {"tle_file": str(tle_file).replace("\\", "/")}
    else:
        if cfg.tle.group is None:
            raise typer.BadParameter("constellation has no CelesTrak group")
        entry = TleCache(cache_dir).get(cfg.tle.group)
        records = entry.records
        tle_meta = {"tle_url": entry.url, "tle_fetched_at": entry.fetched_at.iso()}
    records = filter_records(records, cfg.tle.name_prefix)

    mask_deg = site_cfg.min_elevation_deg if min_elevation is None else min_elevation
    result = predict_passes(
        records, site_cfg.geodetic(), t0, hours * 3600.0, math.radians(mask_deg), step, cfg.name
    )
    carrier = cfg.downlink.centre_hz
    table = format_passes(result, carrier)
    header = (
        f"# {cfg.name} passes over {site_cfg.name} ({site_cfg.lat_deg:.4f}, {site_cfg.lon_deg:.4f}, "
        f"{site_cfg.height_m:.0f} m), mask {mask_deg:.1f} deg\n"
        f"# window {t0.iso()} + {hours:g} h, {len(records)} TLEs, {len(result)} complete passes\n"
        f"# |fD|max evaluated at downlink band centre {carrier / 1e6:.3f} MHz "
        f"(geometric range rate only)\n"
    )
    typer.echo(header + table)

    if save:
        d = run_dir(save)
        (d / "passes.txt").write_text(header + table, encoding="utf-8")
        (d / "passes.csv").write_text(_passes_csv(result, carrier), encoding="utf-8")
        ages = describe_ages(records, t0)
        write_run(
            d,
            "REAL DATA",
            {
                "command": "leo-pnt passes",
                "site": site_cfg.model_dump(),
                "constellation": cfg.model_dump(mode="json"),
                "start_utc": t0.iso(),
                "hours": hours,
                "min_elevation_deg": mask_deg,
                "coarse_step_s": step,
                **tle_meta,
            },
            {
                "label_note": "TLE-based prediction from real published TLEs (no RF measured)",
                "n_tles": len(records),
                "n_passes": len(result),
                "tle_age_days_at_start": ages,
                "max_elevation_deg_max": max((_deg(p.max_elevation_rad) for p in result), default=None),
                "max_abs_doppler_hz_at_centre": max(
                    (carrier / C * p.max_abs_range_rate_mps for p in result), default=None
                ),
                "mean_pass_duration_s": (sum(p.duration_s for p in result) / len(result) if result else None),
            },
        )
        typer.echo(f"saved -> {d}")


@app.command("sim")
def sim_cmd(
    scenario: Path = typer.Option(..., help="Scenario YAML (configs/scenarios/*.yaml)."),
    runs: int | None = typer.Option(None, help="Monte Carlo runs (default from scenario)."),
    seed: int | None = typer.Option(None, help="Override the scenario's Monte Carlo seed."),
    save: str | None = typer.Option(None, help="Save run to results/<date>_<SAVE>/."),
    root: Path = typer.Option(Path("."), help="Repository root for relative paths."),
) -> None:
    """Run a simulation scenario (Monte Carlo) and report accuracy vs the CRLB."""
    import json

    from leo_pnt.apps.results import run_dir, write_run
    from leo_pnt.sim.scenario import load_scenario

    cfg = load_scenario(scenario)
    if seed is not None:
        cfg = cfg.model_copy(update={"monte_carlo": cfg.monte_carlo.model_copy(update={"seed": seed})})
    if cfg.estimator.type in ("ekf", "rts"):
        _sim_ekf(cfg, scenario, runs, save, root)
        return
    from leo_pnt.sim.runner import run_static_batch

    res = run_static_batch(cfg, root, runs)
    metrics = res.metrics
    typer.echo(json.dumps(metrics, indent=2))
    if save:
        d = run_dir(save, root / "results")
        write_run(
            d,
            "SIMULATED",
            {
                "command": "leo-pnt sim",
                "scenario_file": str(scenario).replace("\\", "/"),
                "scenario": cfg.model_dump(mode="json"),
            },
            metrics,
        )
        from leo_pnt.analysis.plots import error_scatter, nees_hist

        error_scatter(
            res.err_enu[res.converged],
            res.crlb_enu,
            d / "horizontal_errors.png",
            f"{cfg.name}: batch LS errors vs CRLB",
            "SIMULATED",
        )
        nees_hist(res.nees[res.converged], 3, d / "nees.png", f"{cfg.name}: position NEES", "SIMULATED")
        typer.echo(f"saved -> {d}")


antenna_app = typer.Typer(
    help="Antenna EM simulation (NEC2 wire antennas, analytic patch).", no_args_is_help=True
)
app.add_typer(antenna_app, name="antenna")
iq_app = typer.Typer(help="Synthetic IQ recordings.", no_args_is_help=True)
app.add_typer(iq_app, name="iq")


@antenna_app.command("sim")
def antenna_sim_cmd(
    config: Path = typer.Argument(..., help="configs/antennas/<name>.yaml"),
    save: str | None = typer.Option(None, help="Save run to results/<date>_<SAVE>/."),
    root: Path = typer.Option(Path("."), help="Repository root."),
) -> None:
    """Design/simulate one antenna: S11, impedance, pattern (RHCP/LHCP), AR, efficiency, sensitivity."""
    import json

    from leo_pnt.antennas.runner import run_antenna, write_antenna_run

    run = run_antenna(config)
    summary = {k: v for k, v in run.metrics.items() if k != "sensitivity"}
    typer.echo(json.dumps(summary, indent=2, default=str))
    if save:
        from leo_pnt.apps.results import run_dir, write_run

        d = run_dir(save, root / "results")
        write_antenna_run(run, d)
        write_run(
            d,
            "SIMULATED",
            {"command": "leo-pnt antenna sim", "config_file": _posix(config), "config": _plain(run.config)},
            run.metrics,
        )
        typer.echo(f"saved -> {d}")


@antenna_app.command("build")
def antenna_build_cmd(
    config: Path = typer.Argument(..., help="configs/antennas/<name>.yaml"),
    results: str | None = typer.Option(
        None, help="Saved simulation run (default: the config's build.results)."
    ),
    root: Path = typer.Option(Path("."), help="Repository root."),
) -> None:
    """Build files for a simulated design: drawings, Gerber/DXF/STL, cut list, tuning steps, BOM.

    Writes hardware/antennas/<name>/ from the config and its saved simulation run (SIMULATED design)."""
    import json

    import yaml

    from leo_pnt.antennas import build

    cfg = yaml.safe_load((root / config).read_text(encoding="utf-8"))
    cfg["_path"] = _posix(config)
    name = str(cfg["name"])
    if cfg.get("type") == "ku_model":
        d = build.ku_package(name, cfg).write(root)
        typer.echo(f"wrote model notes -> {d}")
        return
    run = results or (cfg.get("build") or {}).get("results")
    if not run:
        raise typer.BadParameter("no saved simulation: pass --results or set build.results in the config")
    mfile = root / "results" / run / "metrics.json"
    metrics = json.loads(mfile.read_text(encoding="utf-8"))
    if metrics.get("label") != "SIMULATED":
        raise typer.BadParameter(f"{run} is not a SIMULATED antenna run")
    kind = str(cfg.get("type", "openems_patch"))
    if kind in ("openems_patch", "openems_patch_dual"):
        pk = build.patch_package(name, cfg, metrics, run)
    else:
        dp = metrics["design_params"]
        f = float(cfg["freq_hz"])
        if kind == "qfh":
            pk = build.qfh_package(name, dp, f, run)
        elif kind == "v_dipole":
            pk = build.vdipole_package(name, dp, f, run)
        elif kind == "turnstile":
            pk = build.turnstile_package(name, dp, f, run)
        else:
            raise typer.BadParameter(f"no build package for type {kind!r}")
    d = pk.write(root)
    typer.echo(f"wrote {len(pk.files)} files -> {d}")


@antenna_app.command("compare")
def antenna_compare_cmd(
    antennas: list[Path] = typer.Option(
        [
            Path("configs/antennas/vdipole_137.yaml"),
            Path("configs/antennas/qfh_137.yaml"),
            Path("configs/antennas/turnstile_137.yaml"),
        ],
        "--antenna",
        "-a",
    ),
    link: Path = typer.Option(Path("configs/link/orbcomm.yaml")),
    site: Path = typer.Option(Path("configs/site.yaml")),
    tle_file: Path = typer.Option(..., help="TLE file for the pass geometry."),
    start: str = typer.Option(..., help="Window start, ISO-8601 UTC."),
    hours: float = typer.Option(24.0),
    step: float = typer.Option(10.0, help="Geometry step [s]."),
    min_el: float = typer.Option(0.0, help="Count samples above this elevation [deg]."),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Pass-integrated C/N0 with simulated patterns vs an isotropic antenna (brief 15.3)."""
    import json

    from leo_pnt.antennas.patterns import isotropic
    from leo_pnt.antennas.runner import run_antenna, write_antenna_run
    from leo_pnt.channel.link_budget import LinkParams, compare_antennas, pass_geometry
    from leo_pnt.orbits.tle import load_tle_file

    lp = LinkParams.from_yaml(link)
    runs = {}
    for a in antennas:
        r = run_antenna(a)
        runs[r.name] = r
    pats = {name: r.pattern for name, r in runs.items()}
    pats["isotropic_rhcp_0dBi"] = isotropic(lp.carrier_hz, "RHCP")
    site_cfg = load_site(site)
    t0 = TimeTag.from_iso(start)
    geom = pass_geometry(load_tle_file(tle_file), site_cfg.geodetic(), t0, hours * 3600, step)
    table = compare_antennas(geom, pats, lp, min_el)
    iso = table["isotropic_rhcp_0dBi"]["mean_cn0_dbhz"]
    for row in table.values():
        row["mean_minus_isotropic_db"] = row["mean_cn0_dbhz"] - iso
    typer.echo(json.dumps(table, indent=2))
    if save:
        from leo_pnt.analysis.plots import elevation_cuts
        from leo_pnt.apps.results import run_dir, write_run

        d = run_dir(save, root / "results")
        for name, r in runs.items():
            write_antenna_run(r, d / name)
        elevation_cuts(
            pats,
            lp.tx_polarization,
            d / "elevation_cuts.png",
            f"Realised gain for a {lp.tx_polarization} transmitter",
            "SIMULATED",
        )
        write_run(
            d,
            "SIMULATED",
            {
                "command": "leo-pnt antenna compare",
                "antennas": [_posix(a) for a in antennas],
                "link_file": _posix(link),
                "link": {**{k: v for k, v in lp.__dict__.items() if k != "meta"}, "t_sys_k": lp.t_sys_k},
                "link_meta": _plain(lp.meta),
                "site": site_cfg.model_dump(),
                "tle_file": _posix(tle_file),
                "start_utc": t0.iso(),
                "hours": hours,
                "step_s": step,
                "min_el_deg": min_el,
            },
            {
                "label_note": "simulated patterns; real TLE geometry; EIRP is assumed (see link_meta)",
                "comparison": table,
                "antenna_metrics": {
                    n: {k: v for k, v in r.metrics.items() if k != "sensitivity"} for n, r in runs.items()
                },
            },
        )
        typer.echo(f"saved -> {d}")


@iq_app.command("synth")
def iq_synth_cmd(
    out: Path = typer.Option(
        Path("data/synthetic/orbcomm_synth"), help="SigMF base path (data/ is git-ignored)."
    ),
    tle_file: Path = typer.Option(...),
    site: Path = typer.Option(Path("configs/site.yaml")),
    start: str = typer.Option(
        ..., help="Search start (ISO UTC); the window is centred on the first good pass."
    ),
    duration: float = typer.Option(240.0, help="Recording length [s]."),
    min_pass_el: float = typer.Option(30.0),
    pattern: Path = typer.Option(..., help="Antenna pattern base path (from `antenna sim --save`)."),
    link: Path = typer.Option(Path("configs/link/orbcomm.yaml")),
    eirp_offset_db: float = typer.Option(0.0, help="Added to the configured EIRP (sensitivity runs)."),
    fs: float = typer.Option(153600.0),
    seed: int = typer.Option(0),
) -> None:
    """Write a synthetic Orbcomm SigMF recording from real TLE geometry plus a truth JSON."""
    import dataclasses
    import json

    from leo_pnt.antennas.patterns import AntennaPattern
    from leo_pnt.channel.link_budget import LinkParams
    from leo_pnt.orbits.tle import load_tle_file
    from leo_pnt.sdr.capture import record
    from leo_pnt.sim.iq_scenario import best_window, build_orbcomm_scene

    recs = load_tle_file(tle_file)
    geo = load_site(site).geodetic()
    lp = LinkParams.from_yaml(link)
    lp = dataclasses.replace(lp, eirp_dbw=lp.eirp_dbw + eirp_offset_db)
    st = best_window(recs, geo, TimeTag.from_iso(start), 24.0, duration, min_pass_el)
    sc = build_orbcomm_scene(recs, geo, st, duration, AntennaPattern.load(pattern), lp, fs_hz=fs, seed=seed)
    channels = {f"{e.offset_hz:.1f}": e.sat_id for e in sc.emitters}
    info = record(
        sc.source,
        out,
        duration,
        description="SYNTHETIC Orbcomm-like SDPSK from TLE geometry (not a real recording)",
        hw="synthetic",
        time_source="simulation truth",
        extra={
            "synthetic": True,
            "channels": channels,
            "tle_file": _posix(tle_file),
            "eirp_dbw": lp.eirp_dbw,
        },
    )
    truth = {
        "start_utc": st.iso(),
        "center_hz": sc.center_hz,
        "meta": sc.meta,
        "emitters": [
            {
                "sat_id": e.sat_id,
                "offset_hz": e.offset_hz,
                "f_tx_hz": e.f_tx_hz,
                "t_s": e.t_s.tolist(),
                "doppler_hz": e.doppler_hz.tolist(),
                "el_deg": e.el_deg.tolist(),
                "cn0_dbhz": e.cn0_dbhz.tolist(),
            }
            for e in sc.emitters
        ],
    }
    out.with_name(out.name + ".truth.json").write_text(json.dumps(truth), encoding="utf-8")
    typer.echo(f"wrote {info.data_path} ({info.n_samples} samples, start {st.iso()}), channels {channels}")


@app.command("process")
def process_cmd(
    recording: Path = typer.Argument(..., help="SigMF recording (.sigmf-meta or base path)."),
    tle_file: Path | None = typer.Option(
        None, help="TLEs for Doppler prediction of the channels in the metadata."
    ),
    site: Path = typer.Option(Path("configs/site.yaml")),
    truth: Path | None = typer.Option(None, help="Truth JSON (synthetic recordings) for error statistics."),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Orbcomm front end on a recording: detect/channelise, acquire, track; write observations."""
    import json

    import numpy as np

    from leo_pnt.dsp.frontends.orbcomm import process_source
    from leo_pnt.sdr.capture import SigMFSource

    src = SigMFSource(recording)
    meta = src.info.meta["global"]
    chan_map = {float(k): v for k, v in (meta.get("leo_pnt:channels") or {}).items()}
    channels = sorted(chan_map) if chan_map else None
    predict = {}
    if tle_file is not None and chan_map and src.info.start is not None:
        from leo_pnt.orbits.tle import load_tle_file
        from leo_pnt.sim.iq_scenario import predictor, tle_doppler_predictor

        by_name = {r.name: r for r in load_tle_file(tle_file)}
        geo = load_site(site).geodetic()
        for off, sat in chan_map.items():
            if sat in by_name:
                predict[off] = predictor(
                    *tle_doppler_predictor(
                        by_name[sat], geo, src.info.start, src.info.duration_s, src.center_freq_hz + off
                    )
                )
    res = process_source(src, src.info.duration_s, channels_hz=channels, predict=predict)
    summary: dict[str, Any] = {"channels": []}
    tr = json.loads(truth.read_text(encoding="utf-8")) if truth else None
    for r in res:
        row: dict[str, Any] = {
            "offset_hz": r.offset_hz,
            "sat_hint": chan_map.get(r.offset_hz),
            "tracked": bool(r.trackers()),
        }
        if r.acquisition is not None:
            row["acq_peak_to_noise_db"] = r.acquisition.peak_to_noise_db
        if r.trackers():
            o = r.outputs()
            row.update(
                n_outputs=int(o["t_s"].size),
                lock_fraction=float(np.mean(o["locked"])),
                first_output_s=float(o["t_s"][0]) if o["t_s"].size else None,
                n_doppler_obs=sum(1 for ob in r.observations if ob.kind.value == "DOPPLER"),
                median_sigma_freq_hz=float(np.median(o["sigma_freq_hz"])),
            )
            if tr is not None:
                em = min(tr["emitters"], key=lambda e: abs(e["offset_hz"] - r.offset_hz))
                f_true = em["f_tx_hz"] + np.interp(o["t_s"], em["t_s"], em["doppler_hz"])
                err = o["freq_hz"] + r.offset_hz + tr["center_hz"] - f_true
                ok = (o["locked"] > 0) & (np.arange(err.size) >= 50)
                cn0_true = np.interp(o["t_s"], em["t_s"], em["cn0_dbhz"])
                row.update(
                    truth_sat=em["sat_id"],
                    doppler_err_rms_hz=float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else None,
                    doppler_err_mean_hz=float(np.mean(err[ok])) if ok.any() else None,
                    kf_sigma_mean_hz=float(np.mean(o["sigma_freq_hz"][ok])) if ok.any() else None,
                    rms_over_sigma=float(np.sqrt(np.mean(err[ok] ** 2)) / np.mean(o["sigma_freq_hz"][ok]))
                    if ok.any()
                    else None,
                    truth_cn0_dbhz_range=[float(cn0_true.min()), float(cn0_true.max())],
                )
        summary["channels"].append(row)
    typer.echo(json.dumps(summary, indent=2))
    if save:
        from leo_pnt.apps.results import run_dir, write_run

        d = run_dir(save, root / "results")
        from leo_pnt.core.obs_io import write_observations_csv

        write_observations_csv([ob for r in res for ob in r.observations], d / "observations.csv")
        label: Literal["SIMULATED", "REAL DATA"] = (
            "SIMULATED" if meta.get("leo_pnt:synthetic") else "REAL DATA"
        )
        write_run(
            d,
            label,
            {
                "command": "leo-pnt process",
                "recording_meta": _plain(src.info.meta),
                "tle_file": _posix(tle_file) if tle_file else None,
                "truth_file": _posix(truth) if truth else None,
            },
            summary,
        )
        typer.echo(f"saved -> {d}")


@app.command("capture")
def capture_cmd(
    constellation: str = typer.Option("orbcomm", "--constellation", "-c"),
    site: Path = typer.Option(Path("configs/site.yaml")),
    hours: float = typer.Option(12.0),
    start: str | None = typer.Option(None),
    tle_file: Path | None = typer.Option(None),
    cache_dir: Path = typer.Option(Path("data/tle")),
    config_dir: Path = typer.Option(Path("configs")),
    sample_rate: float = typer.Option(1.2288e6),
    min_max_el: float = typer.Option(20.0, help="Only passes culminating above this [deg]."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the plan only."),
    device: str = typer.Option("rtlsdr", help="rtlsdr | soapy"),
    out_dir: Path = typer.Option(Path("data/recordings")),
    gain: str = typer.Option("auto"),
    ppm: int = typer.Option(0),
) -> None:
    """Plan (and with hardware, record) pass-driven SigMF captures."""
    import time as _time

    from leo_pnt.channel.geometry import predict_passes
    from leo_pnt.orbits.tle import TleCache, filter_records, load_tle_file
    from leo_pnt.sdr.scheduler import format_jobs, plan_captures

    site_cfg = load_site(site)
    cfg = load_constellation(constellation, config_dir)
    t0 = TimeTag.from_iso(start) if start else TimeTag.now()
    if tle_file is not None:
        records = load_tle_file(tle_file)
    else:
        if cfg.tle.group is None:
            raise typer.BadParameter("constellation has no CelesTrak group")
        records = TleCache(cache_dir).get(cfg.tle.group).records
    records = filter_records(records, cfg.tle.name_prefix)
    passes = predict_passes(
        records,
        site_cfg.geodetic(),
        t0,
        hours * 3600,
        math.radians(site_cfg.min_elevation_deg),
        20.0,
        cfg.name,
    )
    jobs = plan_captures(passes, cfg.downlink.centre_hz, sample_rate, min_max_elevation_deg=min_max_el)
    typer.echo(format_jobs(jobs))
    if dry_run:
        return
    from leo_pnt.sdr.capture import RtlSdrSource, SoapySource, record  # pragma: no cover - hardware

    for j in jobs:  # pragma: no cover - hardware
        wait = j.start.seconds_since(TimeTag.now())
        if wait < -j.duration_s:
            continue
        if wait > 0:
            typer.echo(f"waiting {wait:.0f} s for {j.name()}")
            _time.sleep(wait)
        src = (
            RtlSdrSource(j.center_freq_hz, j.sample_rate_hz, gain if gain == "auto" else float(gain), ppm)
            if device == "rtlsdr"
            else SoapySource(j.center_freq_hz, j.sample_rate_hz)
        )
        try:
            dur = j.stop.seconds_since(TimeTag.now())
            info = record(
                src,
                out_dir / j.name(),
                dur,
                hw=device,
                description=f"{cfg.name} pass capture: {', '.join(j.sats)}",
                extra={"sats_predicted": j.sats, "site_name": site_cfg.name},
            )
            typer.echo(f"recorded {info.data_path}")
        finally:
            src.close()


@app.command("fix")
def fix_cmd(
    observations: Path = typer.Argument(..., help="observations.csv from `leo-pnt process`."),
    tle_file: Path = typer.Option(...),
    prior_lat: float = typer.Option(..., help="Coarse prior latitude [deg]."),
    prior_lon: float = typer.Option(..., help="Coarse prior longitude [deg]."),
    prior_h: float = typer.Option(0.0, help="Prior / assumed height [m]."),
    grid_half_width: float = typer.Option(8.0, help="Grid search half width [deg]."),
    grid_step: float = typer.Option(0.25),
    sats: list[str] | None = typer.Option(None, "--sat", help="Use only these satellites (repeatable)."),
    height_sigma: float | None = typer.Option(None, help="Height constraint sigma [m] (uses --prior-h)."),
    truth_site: Path | None = typer.Option(
        None, help="Site YAML with the true position (SIMULATED or surveyed)."
    ),
    label: str = typer.Option("SIMULATED", help="SIMULATED or REAL DATA (must match the observations)."),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Static Doppler fix: association, mirror-aware initialisation, batch least squares."""
    import json

    import numpy as np

    from leo_pnt.core.obs_io import read_observations_csv
    from leo_pnt.estimation.batch_ls import StaticOptions
    from leo_pnt.estimation.fix import static_fix
    from leo_pnt.orbits.tle import load_tle_file

    if label not in ("SIMULATED", "REAL DATA"):
        raise typer.BadParameter("label must be SIMULATED or REAL DATA")
    obs = read_observations_csv(observations)
    recs = load_tle_file(tle_file)
    opts = StaticOptions(
        estimate_sat_freq=True,
        sat_freq_prior_sigma=1e-5,
        height_constraint_m=prior_h if height_sigma else None,
        height_sigma_m=height_sigma or 5.0,
    )
    rep = static_fix(
        obs,
        recs,
        prior_lat,
        prior_lon,
        prior_h,
        opts=opts,
        grid_half_width_deg=grid_half_width,
        grid_step_deg=grid_step,
        sats=sats,
    )
    lat, lon, h = rep.lat_lon_h()
    best = rep.init.best
    from leo_pnt.estimation.models import K_DOP

    dop = rep.batch.kind == K_DOP
    out: dict[str, Any] = {
        "solution": {"lat_deg": lat, "lon_deg": lon, "h_m": h, "enu_sigma_m": rep.enu_sigma_m().tolist()},
        "chi2": best.chi2,
        "dof": best.dof,
        "chi2_per_dof": best.chi2 / best.dof,
        "ambiguity_resolved": rep.init.resolved,
        "delta_chi2_second_solution": rep.init.delta_chi2 if np.isfinite(rep.init.delta_chi2) else None,
        "n_distinct_solutions": len(rep.init.solutions),
        "n_hypotheses": len(rep.hypotheses),
        "hypotheses": [h_.source for h_ in rep.hypotheses],
        "assignments": [a.__dict__ for a in rep.assignments],
        "n_obs": len(rep.batch),
        "sats": list(rep.batch.sat_ids),
        "doppler_residual_rms_hz": {
            s: float(np.sqrt(np.mean(rep.residual_hz[dop & (rep.batch.sat == i)] ** 2)))
            for i, s in enumerate(rep.batch.sat_ids)
            if np.any(dop & (rep.batch.sat == i))
        },
    }
    truth_ecef = None
    if truth_site is not None:
        from leo_pnt.core.frames import geodetic_to_ecef

        ts = load_site(truth_site)
        g = ts.geodetic()
        truth_ecef = geodetic_to_ecef(g.lat_rad, g.lon_rad, g.height_m)
        e = rep.error_enu_m(truth_ecef)
        out["error_enu_m"] = e.tolist()
        out["horizontal_error_m"] = float(np.hypot(e[0], e[1]))
        out["solutions_vs_truth"] = rep.solution_errors(truth_ecef)
        if ts.approximate:
            out["truth_note"] = "truth site is APPROXIMATE (not surveyed): errors are not accuracy figures"
    typer.echo(json.dumps(out, indent=2, default=float))
    if save:
        from leo_pnt.analysis.plots import grid_cost_plot, residual_plot
        from leo_pnt.apps.results import run_dir, write_run
        from leo_pnt.core.frames import ecef_to_geodetic

        d = run_dir(save, root / "results")
        sat_lab = [rep.batch.sat_ids[i] for i in rep.batch.sat]
        residual_plot(
            rep.batch.t_s[dop],
            rep.residual_hz[dop],
            [s for s, m in zip(sat_lab, dop, strict=True) if m],
            d / "doppler_residuals.png",
            "Post-fit Doppler residuals",
            label,
        )
        if rep.grid is not None:
            marks = {"solution": (lat, lon)}
            for k, (hh, _) in enumerate(rep.init.solutions[1:4]):
                la_, lo_, _ = hh.lat_lon_h
                marks[f"other start {k + 1}"] = (la_, lo_)
            if truth_ecef is not None:
                tl, tn, _ = ecef_to_geodetic(truth_ecef)
                marks["truth"] = (math.degrees(float(tl)), math.degrees(float(tn)))
            marks["prior"] = (prior_lat, prior_lon)
            grid_cost_plot(
                rep.grid.lat_deg,
                rep.grid.lon_deg,
                rep.grid.cost,
                marks,
                d / "grid_cost.png",
                "Doppler grid-search cost",
                label,
            )
        write_run(
            d,
            label,  # type: ignore[arg-type]
            {
                "command": "leo-pnt fix",
                "observations": _posix(observations),
                "tle_file": _posix(tle_file),
                "prior": [prior_lat, prior_lon, prior_h],
                "grid": [grid_half_width, grid_step],
                "sats": sats,
                "height_sigma_m": height_sigma,
                "truth_site": _posix(truth_site),
            },
            out,
        )
        typer.echo(f"saved -> {d}")


@app.command("report")
def report_cmd(
    week: int | None = typer.Option(None, help="Week number to (re)build figures for."),
    all_weeks: bool = typer.Option(False, "--all", help="All weeks with a figure set."),
    root: Path = typer.Option(Path("."), help="Repository root."),
) -> None:
    """Build the weekly figures from saved runs and embed them in docs/weekly/WEEK_XX.md."""
    from leo_pnt.analysis.report import WEEKS, build_week

    weeks = sorted(WEEKS) if all_weeks else ([week] if week is not None else [])
    if not weeks:
        raise typer.BadParameter("give --week N or --all")
    for w in weeks:
        figs, notes = build_week(w, root)
        typer.echo(f"week {w}: {len(figs)} figures" + (f"; skipped: {'; '.join(notes)}" if notes else ""))


@app.command("meteor-study")
def meteor_study_cmd(
    tle_file: Path = typer.Option(Path("tests/fixtures/meteor_2026-12-16.tle")),
    site: Path = typer.Option(Path("configs/site.yaml")),
    start: str = typer.Option("2026-12-16T00:00:00Z", help="Search start for the best pass (ISO UTC)."),
    pattern: Path = typer.Option(Path("results/2026-12-16_week03_antenna_qfh_137/pattern")),
    link: Path = typer.Option(Path("configs/link/meteor_lrpt.yaml")),
    eirp_offsets: str = typer.Option("0,-10,-20,-25,-30", help="Comma-separated EIRP offsets [dB]."),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Meteor LRPT carrier tracking on synthetic QPSK vs C/N0 (SIMULATED)."""

    import yaml

    from leo_pnt.orbits.tle import load_tle_file
    from leo_pnt.sim.meteor_study import run_study

    con = yaml.safe_load((root / "configs/constellations/meteor.yaml").read_text(encoding="utf-8"))
    carriers = {k: float(v["carrier_hz"]) for k, v in con["satellites"].items()}
    offs = [float(x) for x in eirp_offsets.split(",")]
    out = run_study(
        load_tle_file(tle_file),
        load_site(site).geodetic(),
        TimeTag.from_iso(start),
        pattern,
        link,
        carriers,
        offs,
    )
    for c in out["cases"]:
        typer.echo(
            f"{c['sat_id']} EIRP{c['eirp_offset_db']:+.0f} dB  C/N0 {c['true_cn0_dbhz_mean']:.1f} dB-Hz  "
            f"lock {c['lock_fraction']:.2f}  err {c['doppler_err_rms_hz']}  sigma {c['median_sigma_freq_hz']}"
        )
    if save:
        from leo_pnt.apps.results import run_dir, write_run

        d = run_dir(save, root / "results")
        cfg = {
            "command": "leo-pnt meteor-study",
            "tle_file": _posix(tle_file),
            "pattern": _posix(pattern),
            "link": _posix(link),
            "carriers_hz": carriers,
            "eirp_offsets_db": offs,
            "start": start,
        }
        write_run(d, "SIMULATED", cfg, out)
        typer.echo(f"saved -> {d}")


def _sim_ekf(cfg: Any, scenario: Path, runs: int | None, save: str | None, root: Path) -> None:
    import json

    from leo_pnt.sim.ekf_runner import run_ekf_mc

    res = run_ekf_mc(cfg, root, runs)
    typer.echo(json.dumps(res.metrics, indent=2, default=float))
    if not save:
        return
    from leo_pnt.analysis.plots import consistency_plot, error_sigma_plot
    from leo_pnt.apps.results import run_dir, write_run

    d = run_dir(save, root / "results")
    write_run(
        d,
        "SIMULATED",
        {
            "command": "leo-pnt sim",
            "scenario_file": _posix(scenario),
            "runs": runs,
            "scenario": cfg.model_dump(mode="json"),
        },
        res.metrics,
    )
    band = res.metrics["nees"]["band_95"]
    consistency_plot(
        res.t_s,
        {"EKF": res.nees_ekf.mean(axis=0), "RTS": res.nees_rts.mean(axis=0)},
        (band[0], band[1]),
        res.nees_dof,
        d / "nees.png",
        f"{cfg.name}: NEES over {res.nees_ekf.shape[0]} runs",
        "SIMULATED",
    )
    brms = res.metrics["final_rms_enu_m"]["batch_ls"]
    error_sigma_plot(
        res.t_s,
        res.err_enu_ekf,
        res.sig_enu_ekf,
        d / "ekf_error_sigma.png",
        f"{cfg.name}: EKF",
        "SIMULATED",
        brms,
    )
    error_sigma_plot(
        res.t_s,
        res.err_enu_rts,
        res.sig_enu_rts,
        d / "rts_error_sigma.png",
        f"{cfg.name}: RTS",
        "SIMULATED",
        brms,
    )
    typer.echo(f"saved -> {d}")


def _posix(p: Path | None) -> str | None:
    return None if p is None else str(p).replace("\\", "/")


def _plain(x: Any) -> Any:
    import datetime as _dt

    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (_dt.date, _dt.datetime)):
        return x.isoformat()
    return x


if __name__ == "__main__":  # pragma: no cover
    app()


_POSITIONING_REFS = {
    "Orbcomm only, EKF v2 (Week 6 variant d)": "2026-12-16_week06_ekf_v2_ablation_d",
    "Orbcomm + Meteor, one SDR (Week 7)": "2026-12-16_week07_ekf_v2_orbcomm_meteor",
    "Orbcomm + Meteor, 2 h, 10 runs (Week 8)": "2026-12-16_week08_ekf_v2_om_2h",
    "Orbcomm + Meteor + Iridium, 2 h, 10 runs (Week 8)": "2026-12-16_week08_ekf_v2_three_const_2h",
}


def _positioning_refs(root: Path) -> dict[str, str]:
    import json

    out = {}
    for k, run in _POSITIONING_REFS.items():
        f = root / "results" / run / "metrics.json"
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            e = m["final_horizontal_error_m"]["ekf"]
            out[k] = f"final horizontal RMS {e['rms']:.0f} m, p95 {e['p95']:.0f} m (`results/{run}`)"
    return out


@app.command("trade")
def trade_cmd(
    quick: bool = typer.Option(False, help="Tiny resolution for a smoke test (not for the report)."),
    save: str | None = typer.Option(None),
    write_doc: bool = typer.Option(True, help="Write docs/CONSTELLATION_TRADE.md from the saved run."),
    doc_from: str | None = typer.Option(
        None, help="Only re-render the doc from this saved run directory name."
    ),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Constellation trade study: SoP visibility/DOP and the dedicated LEO-PNT design space (SIMULATED)."""
    import dataclasses
    import json

    from leo_pnt.analysis.trade_study import TradeConfig, recommendation, run_trade, write_markdown
    from leo_pnt.apps.results import run_dir, write_run

    if doc_from:
        m = json.loads((root / "results" / doc_from / "metrics.json").read_text(encoding="utf-8"))
        (root / "docs" / "CONSTELLATION_TRADE.md").write_text(write_markdown(m, doc_from), encoding="utf-8")
        typer.echo("wrote docs/CONSTELLATION_TRADE.md")
        return

    cfg = TradeConfig()
    if quick:
        cfg = dataclasses.replace(
            cfg,
            screen_grid_deg=20,
            screen_hours=0.5,
            screen_step_s=900,
            final_grid_deg=20,
            final_days=0.1,
            final_step_s=1800,
            sop_grid_deg=20,
            sop_hours=0.5,
            sop_step_s=900,
            altitudes_km=(1200.0,),
            inclined_totals=(168,),
            polar_totals=(0, 48),
        )
    out = run_trade(root, cfg, log=typer.echo)
    out["recommendation"] = recommendation(out)
    out["positioning_refs"] = _positioning_refs(root)
    if save:
        d = run_dir(save, root / "results")
        write_run(d, "SIMULATED", {"command": "leo-pnt trade", "quick": quick}, out)
        typer.echo(f"saved -> {d}")
        if write_doc:
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            md = write_markdown(m, d.name)
            (root / "docs" / "CONSTELLATION_TRADE.md").write_text(md, encoding="utf-8")
            typer.echo("wrote docs/CONSTELLATION_TRADE.md")


@app.command("orekit-check")
def orekit_check_cmd(
    days: float = typer.Option(7.0),
    step_s: float = typer.Option(1800.0),
    n_sats: int = typer.Option(3),
    degree: int = typer.Option(10, help="Gravity field degree/order of the Orekit reference."),
    data_zip: Path = typer.Option(Path("data/orekit/orekit-data.zip")),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Our Walker (two-body + J2 secular) propagator against an Orekit numerical one (needs .[orekit])."""
    from leo_pnt.apps.results import run_dir, write_run
    from leo_pnt.orbits import orekit_prop
    from leo_pnt.orbits.walker import WalkerShell

    orekit_prop.start(root / data_zip)
    epoch = TimeTag.from_iso("2026-12-16T00:00:00Z")
    out = {}
    for sh in (
        WalkerShell(55.0, 168, 12, 1, 1200e3, name="55deg:168/12/1@1200km"),
        WalkerShell(
            87.0, 48, 6, 1, 1200e3, raan_offset_deg=15.0, phase_offset_deg=7.5, name="87deg:48/6/1@1200km"
        ),
    ):
        r = orekit_prop.walker_vs_orekit(sh, epoch, days, step_s, n_sats, degree)
        out[sh.label] = r
        for s in r["sats"]:
            typer.echo(
                f"{sh.label} {s['sat']}: max {s['max_total_m'] / 1e3:.1f} km, after 1 d "
                f"{s['total_after_1d_m'] / 1e3:.1f} km, "
                f"in-track drift {s['intrack_drift_m_per_day'] / 1e3:.2f} km/day"
            )
    if save:
        d = run_dir(save, root / "results")
        cfg = {
            "command": "leo-pnt orekit-check",
            "days": days,
            "step_s": step_s,
            "n_sats": n_sats,
            "degree": degree,
        }
        write_run(d, "SIMULATED", cfg, {"shells": out})
        typer.echo(f"saved -> {d}")


@app.command("cubesat")
def cubesat_cmd(
    scenario: Path = typer.Option(..., help="configs/cubesat/<name>.yaml"),
    runs: int | None = typer.Option(None),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """LEO-to-LEO: a CubeSat receiver in orbit positioning from GNSS and/or LEO-PNT (SIMULATED)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import yaml

    from leo_pnt.apps.results import run_dir, write_run
    from leo_pnt.sim.cubesat import CubeSatCfg, run_cubesat

    raw = yaml.safe_load(scenario.read_text(encoding="utf-8"))
    cfg = CubeSatCfg.model_validate(raw)
    m = run_cubesat(cfg, root, runs)
    p = m["pos_err_3d_after_30min_m"]
    typer.echo(
        f"{cfg.name}: 3D position error after 30 min p50 {p['p50']:.2f} m, p95 {p['p95']:.2f} m; "
        f"position NEES {m['mean_pos_nees_after_30min']:.2f} (3 if consistent)"
    )
    if save:
        d = run_dir(save, root / "results")
        write_run(d, "SIMULATED", {"command": "leo-pnt cubesat", "scenario": raw}, m)
        s = m["series"]
        fig, ax = plt.subplots(figsize=(8, 4))
        tm = np.array(s["t_s"]) / 60
        ax.plot(tm, s["pos_err_p50_m"], label="3D error median")
        ax.fill_between(tm, s["pos_err_p50_m"], s["pos_err_p95_m"], alpha=0.2, label="to 95th pct")
        ax.plot(tm, s["pos_sigma_mean_m"], "k--", lw=0.8, label="filter 3D σ (mean)")
        ax.set_yscale("log")
        ax.set_xlabel("Minutes")
        ax.set_ylabel("Position error [m]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(f"{cfg.name}: CubeSat receiver in orbit [SIMULATED]", fontsize=10)
        fig.tight_layout()
        fig.savefig(d / "cubesat_error.png", dpi=110)
        plt.close(fig)
        typer.echo(f"saved -> {d}")


@app.command("trade-opt")
def trade_opt_cmd(
    pop: int = typer.Option(24, help="NSGA-II population size."),
    gens: int = typer.Option(10, help="Number of generations."),
    seed: int = typer.Option(1),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """NSGA-II (pymoo) search of the dedicated constellation design space (needs .[opt])."""
    from leo_pnt.analysis.optimize import run_nsga2
    from leo_pnt.analysis.trade_study import TradeConfig
    from leo_pnt.apps.results import run_dir, write_run

    m = run_nsga2(TradeConfig(), pop, gens, seed, log=typer.echo)
    front = sorted((d for d in m["evaluated"] if d.get("pareto")), key=lambda d: d["n_sats"])
    for d in front:
        g = d["global"]
        typer.echo(f"pareto {d['label']}: N={d['n_sats']} >=6 {g['p_ge6']:.4f} PDOP95 {g['pdop_p95']:.2f}")
    if save:
        d = run_dir(save, root / "results")
        write_run(d, "SIMULATED", {"command": "leo-pnt trade-opt", "pop": pop, "gens": gens, "seed": seed}, m)
        typer.echo(f"saved -> {d}")


@app.command("trade-opt-verify")
def trade_opt_verify_cmd(
    search: Path = typer.Option(..., help="results/<run>/metrics.json of a trade-opt run"),
    days: float = typer.Option(3.0),
    max_sats: int = typer.Option(216),
    save: str | None = typer.Option(None),
    root: Path = typer.Option(Path(".")),
) -> None:
    """Re-evaluate NSGA-II winners and the Week 9 baseline on the finer grid over several days."""
    import dataclasses
    import json

    from leo_pnt.analysis.optimize import verify
    from leo_pnt.analysis.trade_study import TradeConfig
    from leo_pnt.apps.results import run_dir, write_run

    s = json.loads(search.read_text(encoding="utf-8"))
    cfg = dataclasses.replace(TradeConfig(), final_days=days)
    m = verify(s, cfg, max_sats=max_sats, log=typer.echo)
    for lab, d in sorted(m["designs"].items(), key=lambda kv: kv[1]["n_sats"]):
        g = d["global"]
        typer.echo(
            f"{lab}: N={d['n_sats']} >=4 {g['p_ge4']:.4f} >=6 {g['p_ge6']:.4f} PDOP95 {g['pdop_p95']:.2f}"
        )
    if save:
        out = run_dir(save, root / "results")
        write_run(
            out, "SIMULATED", {"command": "leo-pnt trade-opt-verify", "search": str(search), "days": days}, m
        )
        typer.echo(f"saved -> {out}")
