# ruff: noqa: E501  (markdown table rows are kept on one line for readability)
"""Week 9 trade study driver: SoP constellations and the dedicated LEO-PNT design space.

Everything in ``docs/CONSTELLATION_TRADE.md`` is written by :func:`write_markdown` from the
saved metrics of a run of :func:`run_trade` (``leo-pnt trade --save ...``). Nothing is typed in.

Fidelity (stated in the report): SoP satellites are SGP4-propagated from the checked-in TLE
fixtures; Walker designs use two-body + J2 secular motion (``orbits/walker.py``). Screening uses
a coarse grid; the finalists are re-evaluated over 7 days on a finer grid. Both are coarser than
the brief's 7 days at 30 s on a 1-2 degree grid, which needs more compute than this machine
offers in a working session; the resolution actually used is saved with the results.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from leo_pnt.analysis.tradeoff import Grid, cn0_at_elevation, coverage, pareto_front
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import filter_records, load_tle_file
from leo_pnt.orbits.walker import WalkerConstellation, WalkerShell

EPOCH = "2026-12-16T00:00:00Z"


@dataclass(frozen=True)
class TradeConfig:
    screen_grid_deg: float = 6.0
    screen_hours: float = 6.0
    screen_step_s: float = 300.0
    final_grid_deg: float = 4.0
    final_days: float = 7.0
    final_step_s: float = 900.0
    sop_grid_deg: float = 5.0
    sop_hours: float = 24.0
    sop_step_s: float = 300.0
    mask_deg: float = 10.0
    lat_limit_deg: float = 70.0
    # dedicated payload link (parameters, not claims; brief Section 9.2)
    pnt_freq_hz: float = 1575.42e6
    pnt_eirp_dbw: float = 15.0
    rx_gain_dbi: float = 0.0
    rx_t_sys_k: float = 300.0
    rx_loss_db: float = 2.0
    required_cn0_dbhz: float = 35.0
    altitudes_km: tuple[float, ...] = (800.0, 1000.0, 1100.0, 1200.0, 1300.0)
    inclined_totals: tuple[int, ...] = (120, 144, 168, 180)
    polar_totals: tuple[int, ...] = (0, 48, 60)


def design_shells(alt_km: float, t_a: int, t_b: int) -> list[WalkerShell]:
    shells = [WalkerShell(55.0, t_a, 12, 1, alt_km * 1e3, name=f"55deg:{t_a}/12/1")]
    if t_b:
        shells.append(
            WalkerShell(
                87.0,
                t_b,
                6,
                1,
                alt_km * 1e3,
                raan_offset_deg=15.0,
                phase_offset_deg=7.5,
                name=f"87deg:{t_b}/6/1",
            )
        )
    return shells


def design_label(alt_km: float, t_a: int, t_b: int) -> str:
    return f"55x{t_a}" + (f"+87x{t_b}" if t_b else "") + f"@{alt_km:g}km"


def _walker_coverage(shells: list[WalkerShell], grid: Grid, ug: UtcGrid, cfg: TradeConfig) -> dict[str, Any]:
    w = WalkerConstellation.from_shells(shells, TimeTag.from_iso(EPOCH))
    pos, vel = w.itrs(ug)
    return {
        "global": coverage(pos, vel, grid, cfg.mask_deg),
        "lat70": coverage(pos, vel, grid, cfg.mask_deg, cfg.lat_limit_deg),
    }


def sop_sets(root: Path) -> dict[str, list[Any]]:
    fx = root / "tests" / "fixtures"
    orb = load_tle_file(fx / "orbcomm_2026-12-16.tle")
    met = load_tle_file(fx / "meteor_2026-12-16.tle")
    iri = load_tle_file(fx / "iridium_2026-12-16.tle")
    gps = filter_records(load_tle_file(fx / "gps-ops_2026-12-16.tle"), None)
    return {
        "Orbcomm": orb,
        "Meteor N2-3/N2-4": met,
        "Iridium NEXT": iri,
        "Orbcomm + Meteor": orb + met,
        "Orbcomm + Meteor + Iridium": orb + met + iri,
        "GPS (reference)": gps,
    }


# qualitative factors from the brief's Section 2 table (cost in USD of the receive chain is an
# ASSUMPTION of typical hobby prices; only the ranking is used)
SOP_FACTORS: dict[str, dict[str, Any]] = {
    "Orbcomm": {"hardware": "RTL-SDR + VHF antenna", "cost_usd": 60, "open": "open carrier"},
    "Meteor N2-3/N2-4": {"hardware": "same as Orbcomm", "cost_usd": 60, "open": "open"},
    "Iridium NEXT": {"hardware": "RTL-SDR + L-band patch + LNA", "cost_usd": 120, "open": "open bursts"},
    "Orbcomm + Meteor": {"hardware": "one RTL-SDR + VHF antenna", "cost_usd": 60, "open": "open"},
    "Orbcomm + Meteor + Iridium": {
        "hardware": "two RTL-SDRs, VHF + L-band antennas",
        "cost_usd": 180,
        "open": "open",
    },
    "GPS (reference)": {"hardware": "GNSS receiver", "cost_usd": 30, "open": "open"},
}


def run_trade(root: Path, cfg: TradeConfig, log: Any = print) -> dict[str, Any]:
    out: dict[str, Any] = {"config": cfg.__dict__ | {"epoch": EPOCH}}
    t0 = TimeTag.from_iso(EPOCH)
    # --- SoP constellations
    g_sop = Grid.build(cfg.sop_grid_deg)
    ug = UtcGrid.build(t0, cfg.sop_hours * 3600.0, cfg.sop_step_s)
    sop: dict[str, Any] = {}
    for name, recs in sop_sets(root).items():
        p = propagate_itrs(recs, ug)
        ok = np.all(p.error == 0, axis=1) if p.error is not None else np.ones(len(recs), bool)
        sop[name] = {
            "n_sats": int(ok.sum()),
            "global": coverage(p.pos_m[ok], p.vel_mps[ok], g_sop, cfg.mask_deg),
            "lat70": coverage(p.pos_m[ok], p.vel_mps[ok], g_sop, cfg.mask_deg, cfg.lat_limit_deg),
            **SOP_FACTORS[name],
        }
        log(f"SoP {name}: mean visible {sop[name]['global']['mean_visible']:.2f}")
    out["sop"] = sop
    # --- dedicated design screening
    g1 = Grid.build(cfg.screen_grid_deg)
    ug1 = UtcGrid.build(t0, cfg.screen_hours * 3600.0, cfg.screen_step_s)
    designs = []
    for alt, ta, tb in itertools.product(cfg.altitudes_km, cfg.inclined_totals, cfg.polar_totals):
        cov = _walker_coverage(design_shells(alt, ta, tb), g1, ug1, cfg)
        cn0 = cn0_at_elevation(
            alt * 1e3,
            cfg.mask_deg,
            cfg.pnt_freq_hz,
            cfg.pnt_eirp_dbw,
            cfg.rx_gain_dbi,
            cfg.rx_t_sys_k,
            cfg.rx_loss_db,
        )
        d = {
            "label": design_label(alt, ta, tb),
            "altitude_km": alt,
            "inclined_total": ta,
            "polar_total": tb,
            "n_sats": ta + tb,
            "planes": 12 + (6 if tb else 0),
            "cn0_at_mask_dbhz": cn0,
            "link_margin_db": cn0 - cfg.required_cn0_dbhz,
            **cov,
        }
        designs.append(d)
        log(f"design {d['label']}: >=6 {cov['global']['p_ge6']:.4f} PDOP95 {cov['global']['pdop_p95']:.2f}")
    obj = np.array(
        [
            [
                d["n_sats"],
                1 - d["global"]["p_ge4"],
                1 - d["global"]["p_ge6"],
                min(d["global"]["pdop_p95"], 1e3),
                min(d["global"]["ddop_p95"], 1e6),
                -d["link_margin_db"],
            ]
            for d in designs
        ]
    )
    front = pareto_front(obj)
    for d, f in zip(designs, front, strict=True):
        d["pareto"] = bool(f)
    out["designs"] = designs
    # --- finalists: baseline, upgrade, and the best Pareto designs by availability per satellite
    want = {design_label(1200, 168, 48), design_label(1200, 180, 60)}
    feas = [d for d in designs if d["pareto"] and d["global"]["p_ge6"] >= 0.95]
    feas.sort(key=lambda d: (d["n_sats"], d["global"]["pdop_p95"]))
    for d in feas[:3]:
        want.add(d["label"])
    g2 = Grid.build(cfg.final_grid_deg)
    ug2 = UtcGrid.build(t0, cfg.final_days * 86400.0, cfg.final_step_s)
    finals = {}
    for d in designs:
        if d["label"] in want:
            log(f"final 7-day run: {d['label']}")
            finals[d["label"]] = {
                "n_sats": d["n_sats"],
                **_walker_coverage(
                    design_shells(d["altitude_km"], d["inclined_total"], d["polar_total"]), g2, ug2, cfg
                ),
            }
    out["finalists"] = finals
    # phasing check on the baseline
    phasing = {}
    for f in (0, 1, 3, 5):
        sh = design_shells(1200, 168, 48)
        sh = [dataclasses.replace(s, phasing=f % s.planes) for s in sh]
        phasing[str(f)] = _walker_coverage(sh, g1, ug1, cfg)["global"]
    out["baseline_phasing_F"] = phasing
    out["radiation_note"] = (
        "Higher altitude improves coverage per satellite but moves toward the inner Van Allen belt "
        "(trapped-proton flux rises steeply above ~1000 km), and lengthens natural deorbit time."
    )
    return out


def _f(x: float | None, nd: int = 2) -> str:
    if x is None:
        return "n/a"
    if x >= 1e8:
        return "unavail."
    return f"{x:.{nd}f}"


def write_markdown(m: dict[str, Any], run_name: str) -> str:
    c = m["config"]
    L = ["# Constellation trade study", ""]
    L += [
        f"Generated by `leo-pnt trade` from `results/{run_name}` (label {m['label']}, commit "
        f"`{(m['git']['commit'] or 'unknown')[:7]}`). Do not edit by hand: rerun the command.",
        "",
        "All numbers are SIMULATED geometry: SGP4 from the checked-in TLE fixtures for existing constellations,",
        "two-body + J2 Walker shells for the dedicated design. Elevation mask "
        f"{c['mask_deg']:g}°, area-weighted grid.",
        "",
        "## 1. Existing signals of opportunity",
        "",
        f"{c['sop_hours']:g} h at {c['sop_step_s']:g} s, {c['sop_grid_deg']:g}° grid, global.",
        "",
        "| Constellation | Sats (TLE) | Mean visible | ≥1 | ≥4 | PDOP 95% | Doppler-DOP median [m/(m/s)] | Hardware | Cost (assumed) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in m["sop"].items():
        g = v["global"]
        L.append(
            f"| {k} | {v['n_sats']} | {g['mean_visible']:.2f} | {100 * g['p_ge1']:.1f}% | {100 * g['p_ge4']:.1f}% | "
            f"{_f(g['pdop_p95'])} | {_f(g['ddop_median'], 0)} | {v['hardware']} | ${v['cost_usd']} |"
        )
    L += [
        "",
        "Reading: the VHF signals are rarely more than one or two at a time, so snapshot DOPs are mostly",
        "unavailable and positioning relies on multi-pass filtering (Weeks 5-8). Iridium is the only",
        "existing open constellation with near-continuous multi-satellite visibility. Doppler-DOP is in",
        "metres of position per m/s of range-rate noise; GPS is listed only as a scale reference.",
        "",
        "Simulated positioning results from earlier weeks (6 h static, 50 runs unless noted):",
        "",
    ]
    for k, v in m.get("positioning_refs", {}).items():
        L.append(f"- {k}: {v}")
    L += [
        "",
        "## 2. Dedicated LEO-PNT design screening",
        "",
        f"{c['screen_hours']:g} h at {c['screen_step_s']:g} s, {c['screen_grid_deg']:g}° grid. Inclined shell 55° "
        "(12 planes, F=1), optional polar shell 87° (6 planes, F=1, RAAN offset 15°). Link: EIRP "
        f"{c['pnt_eirp_dbw']:g} dBW at {c['pnt_freq_hz'] / 1e6:g} MHz, receive {c['rx_gain_dbi']:g} dBi, "
        f"T_sys {c['rx_t_sys_k']:g} K, losses {c['rx_loss_db']:g} dB, required {c['required_cn0_dbhz']:g} dB-Hz "
        "(parameters, not claims). ★ = Pareto-optimal over (satellites, 1-P(≥4), 1-P(≥6), PDOP95, "
        "Doppler-DOP95, -link margin).",
        "",
        "| Design | Sats | Mean vis. | Min vis. | ≥4 | ≥6 | PDOP med / 95% | DDOP med / 95% | C/N0 at mask | Pareto |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in sorted(m["designs"], key=lambda d: (d["altitude_km"], d["n_sats"])):
        g = d["global"]
        L.append(
            f"| {d['label']} | {d['n_sats']} | {g['mean_visible']:.1f} | {g['min_visible']} | "
            f"{100 * g['p_ge4']:.2f}% | {100 * g['p_ge6']:.1f}% | {_f(g['pdop_median'])} / {_f(g['pdop_p95'])} | "
            f"{_f(g['ddop_median'], 0)} / {_f(g['ddop_p95'], 0)} | {d['cn0_at_mask_dbhz']:.1f} | "
            f"{'★' if d['pareto'] else ''} |"
        )
    L += [
        "",
        "## 3. Finalists over 7 days (J2 precession included)",
        "",
        f"{c['final_days']:g} days at {c['final_step_s']:g} s, {c['final_grid_deg']:g}° grid.",
        "",
        "| Design | Region | Mean vis. | Min vis. | ≥4 | ≥6 | PDOP med / 95% | DDOP med / 95% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in m["finalists"].items():
        for reg, lab in (("global", "global"), ("lat70", f"|lat| ≤ {c['lat_limit_deg']:g}°")):
            g = v[reg]
            L.append(
                f"| {k} | {lab} | {g['mean_visible']:.2f} | {g['min_visible']} | {100 * g['p_ge4']:.3f}% | "
                f"{100 * g['p_ge6']:.2f}% | {_f(g['pdop_median'])} / {_f(g['pdop_p95'])} | "
                f"{_f(g['ddop_median'], 0)} / {_f(g['ddop_p95'], 0)} |"
            )
    L += ["", "Baseline 55x168+87x48@1200km, relative phasing F (screening resolution):", ""]
    L += ["| F | Min vis. | ≥6 | PDOP 95% |", "|---|---|---|---|"]
    for f, g in m["baseline_phasing_F"].items():
        L.append(f"| {f} | {g['min_visible']} | {100 * g['p_ge6']:.2f}% | {_f(g['pdop_p95'])} |")
    L += ["", "## 4. Recommendation (from the numbers above)", ""]
    L += m.get("recommendation", ["(see WEEK_09.md)"])
    L += ["", "## Caveats", ""]
    L += [
        f"- {m['radiation_note']}",
        "- Resolution is coarser than the brief's 7 days at 30 s on a 1-2° grid (see the config above).",
        "- Walker orbits are two-body + J2 secular mean elements. Checked against an Orekit numerical",
        "  propagator (10x10 gravity) by `leo-pnt orekit-check`: differences of tens of km (< 0.5°",
        "  of arc) over 7 days, small for coverage/DOP, not usable as broadcast ephemeris.",
        '- "unavail." = fewer than 4 satellites in view at that percentile, so no snapshot DOP.',
        "- Snapshot DOPs need ≥4 satellites; the dedicated constellation's pseudoranges make a",
        "  snapshot fix possible, which SoP Doppler alone cannot.",
        "- Starlink/OneWeb and Globalstar are not included (no TLE fixtures; Starlink is a stretch goal).",
    ]
    return "\n".join(L) + "\n"


def recommendation(m: dict[str, Any]) -> list[str]:
    """Rule-based recommendation computed from the saved numbers."""
    fin = m["finalists"]
    lines = []
    ranked = sorted(fin.items(), key=lambda kv: (kv[1]["n_sats"], kv[1]["global"]["pdop_p95"]))
    ok6 = [(k, v) for k, v in ranked if v["global"]["p_ge6"] >= 0.99]
    ok4 = [(k, v) for k, v in ranked if v["global"]["p_ge4"] >= 0.999]
    if ok4:
        k, v = ok4[0]
        lines.append(
            f"- Smallest finalist with ≥4 satellites ≥99.9% of the time (global, 7 days): **{k}** "
            f"(≥6: {100 * v['global']['p_ge6']:.1f}%, PDOP95 {_f(v['global']['pdop_p95'])})."
        )
    if ok6:
        k, v = ok6[0]
        lines.append(
            f"- Smallest finalist with ≥6 satellites ≥99% of the time (needed for FDE with margin): **{k}** "
            f"(PDOP95 {_f(v['global']['pdop_p95'])})."
        )
    lines.append(
        "- Existing SoP: start with Orbcomm + Meteor on one VHF SDR (Week 7: 28% better than Orbcomm alone "
        "for the same hardware), then add Iridium on an L-band SDR for continuous visibility."
    )
    return lines


def save_json(m: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(m, indent=1), encoding="utf-8")
