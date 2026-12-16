"""Week 10: GNSS outages, spoofing truth model and the GNSS/LEO consistency monitor."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from leo_pnt.sim.ekf_runner import run_ekf_mc
from leo_pnt.sim.scenario import load_scenario

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "configs" / "scenarios"


def test_week10_scenarios_load() -> None:
    names = sorted(p.stem for p in SC.glob("w10_*.yaml"))
    assert len(names) == 22
    for n in names:
        cfg = load_scenario(SC / f"{n}.yaml")
        if "jammed" in n:
            assert cfg.groups[0].outages
        if "spoofed" in n:
            assert cfg.groups[0].spoof is not None
        if "monitor" in n:
            assert cfg.estimator.consistency_frontend == "gnss0"


def test_spoofing_detected_by_gnss_leo_monitor() -> None:
    cfg = load_scenario(SC / "w10_tight_spoofed_monitor.yaml")
    cfg = cfg.model_copy(update={"duration_s": 1800.0})
    g = cfg.groups[0]
    assert g.spoof is not None
    spoof = g.spoof.model_copy(update={"start_s": 600.0, "drag_mps": 3.0})
    cfg.groups[0] = g.model_copy(update={"spoof": spoof})
    m = run_ekf_mc(cfg, ROOT, runs=2).metrics["gnss_leo"]
    al = m["consistency_alarm"]
    assert al["runs_alarm_before_spoofing_started"] == 0.0
    assert al["detection_rate"] == 1.0
    assert al["time_to_alarm_s"]["max"] < 1200.0


def test_outage_removes_gnss_rows_and_is_reported() -> None:
    cfg = load_scenario(SC / "w10_gnss_jammed.yaml")
    cfg = cfg.model_copy(update={"duration_s": 1500.0})
    g = cfg.groups[0]
    o = g.outages[0].model_copy(update={"start_s": 600.0, "duration_s": 600.0})
    cfg.groups[0] = g.model_copy(update={"outages": [o]})
    m = run_ekf_mc(cfg, ROOT, runs=2).metrics["gnss_leo"]
    w = m["windows"]["GPS_outage0"]
    assert w["epochs_with_update"] == 0  # GNSS-only: no measurements at all in the window
    assert np.isfinite(m["h_err_all_epochs_after_600s_m"]["p50"])


def test_loose_fixes_and_barometer_run() -> None:
    cfg = load_scenario(SC / "w10_loose_open.yaml").model_copy(update={"duration_s": 900.0})
    cfg = cfg.model_copy(
        update={"estimator": cfg.estimator.model_copy(update={"baro_sigma_m": 0.5, "baro_bias_sigma_m": 1.0})}
    )
    m = run_ekf_mc(cfg, ROOT, runs=1).metrics
    # GNSS fixes every epoch give metre-level horizontal error after 10 min
    assert m["gnss_leo"]["h_err_all_epochs_after_600s_m"]["max"] < 20.0
    assert "drift:gnss0" not in m["states"]


def test_dedicated_constellation_scenario_loads() -> None:
    cfg = load_scenario(SC / "w10_ded216_sop.yaml")
    assert cfg.groups[0].walker is not None
    assert sum(s.total for s in cfg.groups[0].walker) == 216
