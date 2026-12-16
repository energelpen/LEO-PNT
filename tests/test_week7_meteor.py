"""Week 7: Meteor-M LRPT (QPSK) carrier tracking on synthetic IQ and Orbcomm+Meteor fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leo_pnt.antennas.patterns import AntennaPattern
from leo_pnt.channel.link_budget import LinkParams
from leo_pnt.core.config import load_site
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import ObsKind
from leo_pnt.dsp.frontends.meteor import meteor_config, process_meteor
from leo_pnt.orbits.tle import load_tle_file
from leo_pnt.sim.iq_scenario import best_window, build_orbcomm_scene, predictor, tle_doppler_predictor

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "meteor_2026-12-16.tle"
PATTERN = ROOT / "results" / "2026-12-16_week03_antenna_qfh_137" / "pattern"


def _scene(eirp_offset_db: float, seed: int = 3) -> tuple[object, object, object]:
    recs = [r for r in load_tle_file(FIX) if r.name == "METEOR-M2 3"]
    geo = load_site(ROOT / "configs" / "site.yaml").geodetic()
    st = best_window(recs, geo, TimeTag.from_iso("2026-12-16T00:00:00Z"), 24.0, 20.0, 40.0)
    lp = LinkParams.from_yaml(ROOT / "configs" / "link" / "meteor_lrpt.yaml")
    from dataclasses import replace

    lp = replace(lp, eirp_dbw=lp.eirp_dbw + eirp_offset_db)
    sc = build_orbcomm_scene(
        recs,
        geo,
        st,
        20.0,
        AntennaPattern.load(PATTERN),
        lp,
        fs_hz=288e3,
        center_hz=137.9e6 - 20e3,
        modulation="qpsk",
        symbol_rate=72e3,
        rolloff=0.6,
        tx_freqs_hz={"METEOR-M2 3": 137.9e6},
        seed=seed,
    )
    pr = {sc.emitters[0].offset_hz: predictor(*tle_doppler_predictor(recs[0], geo, st, 20.0, 137.9e6))}
    return sc, pr, st


@pytest.mark.skipif(not PATTERN.with_suffix(".npz").exists(), reason="needs the Week 3 QFH pattern run")
def test_meteor_qpsk_tracking_matches_truth() -> None:
    sc, pr, _ = _scene(0.0)
    e = sc.emitters[0]  # type: ignore[attr-defined]
    res = process_meteor(sc.source, 20.0, [e.offset_hz], predict=pr)  # type: ignore[attr-defined]
    o = res[0].outputs()
    lk = o["locked"].astype(bool)
    assert lk.mean() > 0.9
    f_meas = sc.center_hz + e.offset_hz + o["freq_hz"] - e.f_tx_hz  # type: ignore[attr-defined]
    err = (f_meas - np.interp(o["t_s"], e.t_s, e.doppler_hz))[lk]
    sig = o["sigma_freq_hz"][lk]
    assert np.sqrt(np.mean(err**2)) < 0.05  # Hz; tracker far better than the 0.5 Hz scenario sigma
    assert 0.3 < np.sqrt(np.mean(err**2)) / np.median(sig) < 3.0  # covariance roughly honest
    obs = res[0].observations
    assert obs and all(x.constellation == "meteor" for x in obs)
    assert {x.kind for x in obs} == {ObsKind.DOPPLER, ObsKind.DOPPLER_RATE}


def test_meteor_config_bands() -> None:
    cfg = meteor_config()
    assert cfg.fs_out_hz == 144e3
    # 4th-power tone of the widest searched carrier must stay inside the decimated band
    assert 4 * cfg.acq_window_hz < cfg.fs_out_hz / 2


def test_fusion_scenarios_load() -> None:
    from leo_pnt.sim.scenario import load_scenario

    for name in ("ekf_v2_orbcomm_meteor", "ekf_v2_orbcomm_meteor_sep_lo"):
        sc = load_scenario(ROOT / "configs" / "scenarios" / f"{name}.yaml")
        fes = {g.name: g.frontend for g in sc.groups}
        assert set(fes) == {"orbcomm", "meteor_m23", "meteor_m24"}
        assert (fes["meteor_m23"] == fes["orbcomm"]) == (name == "ekf_v2_orbcomm_meteor")
