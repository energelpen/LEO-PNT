"""Meteor LRPT carrier-tracking study on synthetic IQ (Week 7).

For each EIRP offset (a stand-in for lower elevation, worse antenna or a noisier roof), a
synthetic QPSK recording of one Meteor pass segment is generated from real TLE geometry and the
link budget, then tracked with the 4th-power front end. Reported per case: true C/N0, lock
fraction, Doppler error RMS against truth and the tracker's own sigma. Everything is SIMULATED.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from leo_pnt.antennas.patterns import AntennaPattern
from leo_pnt.channel.link_budget import LinkParams
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import GeodeticPosition
from leo_pnt.dsp.frontends.meteor import process_meteor
from leo_pnt.orbits.tle import TleRecord
from leo_pnt.sim.iq_scenario import best_window, build_orbcomm_scene, predictor, tle_doppler_predictor


def track_case(
    rec: TleRecord,
    site: GeodeticPosition,
    start: TimeTag,
    duration_s: float,
    pattern: AntennaPattern,
    link: LinkParams,
    carrier_hz: float,
    eirp_offset_db: float,
    seed: int,
) -> dict[str, Any]:
    lp = dataclasses.replace(link, eirp_dbw=link.eirp_dbw + eirp_offset_db)
    sc = build_orbcomm_scene(
        [rec],
        site,
        start,
        duration_s,
        pattern,
        lp,
        fs_hz=288e3,
        center_hz=carrier_hz - 20e3,
        modulation="qpsk",
        symbol_rate=72e3,
        rolloff=0.6,
        tx_freqs_hz={rec.name: carrier_hz},
        seed=seed,
    )
    e = sc.emitters[0]
    pr = {e.offset_hz: predictor(*tle_doppler_predictor(rec, site, start, duration_s, carrier_hz))}
    res = process_meteor(sc.source, duration_s, [e.offset_hz], predict=pr)[0]
    o = res.outputs()
    inside = (e.t_s >= 0) & (e.t_s <= duration_s)
    out: dict[str, Any] = {
        "eirp_offset_db": eirp_offset_db,
        "true_cn0_dbhz_mean": float(np.mean(e.cn0_dbhz[inside])),
        "elevation_deg_mean": float(np.mean(e.el_deg[inside])),
        "lock_fraction": 0.0,
        "doppler_err_rms_hz": None,
        "median_sigma_freq_hz": None,
        "n_doppler_obs": 0,
    }
    if o["t_s"].size:
        lk = o["locked"].astype(bool)
        out["lock_fraction"] = float(lk.mean())
        if lk.any():
            f_meas = sc.center_hz + e.offset_hz + o["freq_hz"][lk] - e.f_tx_hz
            err = f_meas - np.interp(o["t_s"][lk], e.t_s, e.doppler_hz)
            out["doppler_err_rms_hz"] = float(np.sqrt(np.mean(err**2)))
            out["median_sigma_freq_hz"] = float(np.median(o["sigma_freq_hz"][lk]))
            out["t_s"] = o["t_s"][lk].tolist()
            out["err_hz"] = err.tolist()
            out["sigma_hz"] = o["sigma_freq_hz"][lk].tolist()
    out["n_doppler_obs"] = sum(1 for x in res.observations if x.kind.name == "DOPPLER")
    return out


def run_study(
    records: list[TleRecord],
    site: GeodeticPosition,
    search_start: TimeTag,
    pattern_path: Path,
    link_path: Path,
    carriers: dict[str, float],
    eirp_offsets_db: list[float],
    duration_s: float = 20.0,
    min_pass_el: float = 40.0,
    seed: int = 3,
) -> dict[str, Any]:
    pattern = AntennaPattern.load(pattern_path)
    link = LinkParams.from_yaml(link_path)
    cases = []
    for rec in records:
        if rec.name not in carriers:
            continue
        st = best_window([rec], site, search_start, 24.0, duration_s, min_pass_el)
        for k, off in enumerate(eirp_offsets_db):
            c = track_case(rec, site, st, duration_s, pattern, link, carriers[rec.name], off, seed + k)
            c["sat_id"] = rec.name
            c["start_utc"] = st.iso()
            cases.append(c)
    return {"cases": cases, "duration_s": duration_s, "antenna": pattern.name, "link": link.name}
