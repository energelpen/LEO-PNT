"""``leo-pnt antenna sim``: build an antenna from its YAML config, simulate it, and write the
outputs listed in brief Section 15.3 (pattern table, S11, efficiency, axial ratio, sensitivity)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from leo_pnt.antennas.patterns import AntennaPattern

F64 = NDArray[np.float64]


@dataclass
class AntennaRun:
    name: str
    kind: str
    pattern: AntennaPattern
    freqs_hz: F64
    s11_db: F64
    metrics: dict[str, Any]
    config: dict[str, Any]


def load_antenna_config(path: str | Path) -> dict[str, Any]:
    cfg: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "type", "freq_hz", "sources", "verified_on"):
        if key not in cfg:
            raise ValueError(f"antenna config {path} is missing {key!r}")
    return cfg


def _elev_summary(p: AntennaPattern, pol: str = "RHCP") -> dict[str, float]:
    am = p.azimuth_mean(pol)
    return {
        f"g_{pol.lower()}_azmean_el{e}_dbi": float(np.interp(e, p.el_deg, am))
        for e in (5, 10, 20, 30, 45, 60, 90)
    }


def _ar_zenith(p: AntennaPattern) -> float:
    return float(p.axial_ratio_db()[-1, 0])


def run_wire(cfg: dict[str, Any]) -> AntennaRun:
    from leo_pnt.antennas import wire

    f = float(cfg["freq_hz"])
    prm = {
        k: (float(v) if isinstance(v, str) and k.endswith("_m") else v)
        for k, v in cfg.get("params", {}).items()
    }
    sigma = float(cfg["conductivity_s_m"]) if cfg.get("conductivity_s_m") is not None else None
    g = cfg.get("ground", {"kind": "free"})
    ground = wire.Ground(g.get("kind", "free"), float(g.get("eps_r", 5.0)), float(g.get("sigma_s_m", 0.01)))
    sweep = tuple(cfg.get("sweep", (0.9 * f, 1.1 * f, 41)))
    kind = cfg["type"]

    def build(delta_m: float = 0.0, height: float | None = None) -> wire.WireModel:
        p = dict(prm)
        if height is not None:
            p["height_m"] = height
        if kind == "v_dipole":
            arm = float(p.pop("arm_m", 0.0)) or designed.params["arm_m"]
            return wire.v_dipole(f, arm + delta_m, **p)
        if kind == "turnstile":
            arm = float(p.pop("arm_m"))
            return wire.turnstile(f, arm + delta_m, **p)
        if kind == "qfh":
            ll = float(p.pop("loop_large_m", 0.0)) or designed.params["loop_large_m"]
            ls = float(p.pop("loop_small_m", 0.0)) or designed.params["loop_small_m"]
            return wire.qfh(f, ll + delta_m, ls + delta_m, **p)
        raise ValueError(kind)

    designed: wire.WireModel
    if cfg.get("design") == "auto" and kind == "v_dipole":
        designed = wire.design_v_dipole(f, **{k: v for k, v in prm.items() if k != "arm_m"})
    elif cfg.get("design") == "auto" and kind == "qfh":
        designed = wire.design_qfh(
            f, **{k: v for k, v in prm.items() if k not in ("loop_large_m", "loop_small_m")}
        )
    else:
        designed = build()
    model = build()
    res = wire.simulate(
        model, f, ground, sweep=(float(sweep[0]), float(sweep[1]), int(sweep[2])), conductivity_s_m=sigma
    )
    i0 = int(np.argmin(np.abs(res.freqs_hz - f)))
    metrics: dict[str, Any] = {
        "model": "NEC2 method of moments (PyNEC)",
        "design_params": _jsonable(model.params),
        "ground": ground.describe(),
        "z_in_ohm_at_f": [float(res.z_in[i0].real), float(res.z_in[i0].imag)],
        "s11_db_at_f": float(np.interp(f, res.freqs_hz, res.s11_db)),
        "s11_min_freq_hz": float(res.freqs_hz[int(np.argmin(res.s11_db))]),
        "s11_10db_bandwidth_hz": res.bandwidth_hz(),
        "radiation_efficiency_free_space": res.efficiency,
        "efficiency_note": "integrated on a 5-degree grid; numerical error about +-1%",
        "axial_ratio_zenith_db": _ar_zenith(res.pattern),
        **_elev_summary(res.pattern, "RHCP"),
        **_elev_summary(res.pattern, "LINEAR"),
    }
    # sensitivity: build error +-1 cm on the resonant lengths, and mast height over the roof
    sens: dict[str, Any] = {}
    for d in (-0.01, 0.01):
        r = wire.simulate(
            build(d),
            f,
            ground,
            sweep=(float(sweep[0]), float(sweep[1]), int(sweep[2])),
            conductivity_s_m=sigma,
        )
        sens[f"length_{d * 100:+.0f}cm"] = {
            "s11_db_at_f": float(np.interp(f, r.freqs_hz, r.s11_db)),
            "s11_min_freq_hz": float(r.freqs_hz[int(np.argmin(r.s11_db))]),
            "axial_ratio_zenith_db": _ar_zenith(r.pattern),
        }
    for h in (0.5, 3.0):
        r = wire.simulate(build(0.0, h), f, ground, sweep=(f, f, 1), conductivity_s_m=sigma)
        sens[f"height_{h:g}m"] = {k: v for k, v in _elev_summary(r.pattern, "RHCP").items()}
    r = wire.simulate(model, f, wire.Ground("free"), sweep=(f, f, 1), conductivity_s_m=sigma)
    sens["free_space"] = _elev_summary(r.pattern, "RHCP")
    metrics["sensitivity"] = sens
    return AntennaRun(cfg["name"], kind, res.pattern, res.freqs_hz, res.s11_db, metrics, cfg)


def run_patch(cfg: dict[str, Any]) -> AntennaRun:
    from leo_pnt.antennas import patch

    f = float(cfg["freq_hz"])
    sub = {"FR4": patch.FR4, "RO4003C": patch.RO4003C}[cfg.get("substrate", "FR4")]
    d = patch.design_patch(f, sub, cfg.get("params", {}).get("sense", "RHCP"))
    sweep = cfg.get("sweep", (0.9 * f, 1.1 * f, 401))
    freqs = np.linspace(float(sweep[0]), float(sweep[1]), int(sweep[2]))
    pat = d.pattern()
    metrics: dict[str, Any] = {
        "model": "analytic cavity / transmission-line model, infinite ground plane",
        "substrate": {
            "name": sub.name,
            "eps_r": sub.eps_r,
            "tan_d": sub.tan_d,
            "h_m": sub.h_m,
            "source": sub.source,
        },
        "side_m": d.side_m,
        "corner_truncation_leg_m": d.trunc_m,
        "feed_from_edge_m": d.feed_from_edge_m,
        "q_total": d.q_total,
        "q_rad": d.q_rad,
        "radiation_efficiency": d.eff_rad,
        "mode_freqs_hz": [d.f_low_hz, d.f_high_hz],
        "s11_db_at_f": float(d.s11_db(np.array([f]))[0]),
        "axial_ratio_broadside_db_at_f": float(d.axial_ratio_broadside_db(np.array([f]))[0]),
        "axial_ratio_zenith_db": _ar_zenith(pat),
        **_elev_summary(pat, "RHCP"),
        "sensitivity": patch.sensitivity(d),
    }
    return AntennaRun(cfg["name"], "patch", pat, freqs, d.s11_db(freqs), metrics, cfg)


def run_antenna(path: str | Path) -> AntennaRun:
    cfg = load_antenna_config(path)
    if cfg["type"] in ("v_dipole", "qfh", "turnstile"):
        return run_wire(cfg)
    if cfg["type"] == "patch":
        return run_patch(cfg)
    raise ValueError(f"unknown antenna type {cfg['type']!r}")


def write_antenna_run(run: AntennaRun, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    run.pattern.save(directory / "pattern")
    run.pattern.to_csv(directory / "pattern.csv")
    np.savetxt(
        directory / "s11.csv",
        np.column_stack([run.freqs_hz, run.s11_db]),
        delimiter=",",
        header="freq_hz,s11_db",
        comments="",
        fmt="%.6g",
    )
    from leo_pnt.analysis.plots import antenna_summary_plot

    antenna_summary_plot(
        run.pattern, run.freqs_hz, run.s11_db, directory / "summary.png", run.name, "SIMULATED"
    )


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x
