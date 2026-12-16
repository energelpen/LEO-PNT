"""``leo-pnt`` command-line interface (typer)."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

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
    save: str | None = typer.Option(None, help="Save run to results/<date>_<SAVE>/."),
    root: Path = typer.Option(Path("."), help="Repository root for relative paths."),
) -> None:
    """Run a simulation scenario (Monte Carlo) and report accuracy vs the CRLB."""
    import json

    from leo_pnt.apps.results import run_dir, write_run
    from leo_pnt.sim.scenario import load_scenario

    cfg = load_scenario(scenario)
    if cfg.estimator.type != "batch":
        raise typer.BadParameter(f"estimator {cfg.estimator.type!r} not available yet")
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


if __name__ == "__main__":  # pragma: no cover
    app()
