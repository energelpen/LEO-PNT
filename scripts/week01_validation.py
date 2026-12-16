"""Week 1 validation run: our SGP4/ITRS and pass prediction vs Skyfield reference.

Writes results/<date>_week01_validation/ (config.yaml, metrics.json). Offline (uses the
checked-in TLE fixture). Usage: python scripts/week01_validation.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from skyfield.api import EarthSatellite, wgs84
from skyfield.framelib import itrs

from leo_pnt.apps.results import run_dir, write_run
from leo_pnt.channel.geometry import predict_passes
from leo_pnt.core.time import TimeTag, UtcGrid, timescale
from leo_pnt.core.types import GeodeticPosition
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import load_tle_file

ROOT = Path(__file__).resolve().parents[1]
TLE = ROOT / "tests" / "fixtures" / "orbcomm_2026-12-16.tle"
START = "2026-12-16T06:00:00Z"
HOURS, STEP, MASK = 24.0, 60.0, 10.0
SITE = (51.4769, -0.0005, 46.0)


def main() -> None:
    ts = timescale()
    recs = load_tle_file(TLE)
    t0 = TimeTag.from_iso(START)
    grid = UtcGrid.build(t0, HOURS * 3600, STEP)
    res = propagate_itrs(recs, grid)
    t = grid.to_skyfield()
    dpos, dvel = [], []
    for i, r in enumerate(recs):
        p, v = EarthSatellite(r.line1, r.line2, r.name, ts).at(t).frame_xyz_and_velocity(itrs)
        dpos.append(np.linalg.norm(res.pos_m[i] - p.m.T, axis=1))
        dvel.append(np.linalg.norm(res.vel_mps[i] - v.m_per_s.T, axis=1))
    dp, dv = np.concatenate(dpos), np.concatenate(dvel)

    site = GeodeticPosition.from_degrees(*SITE)
    top = wgs84.latlon(*SITE)
    ours = predict_passes(recs, site, t0, HOURS * 3600, math.radians(MASK))
    errs: dict[str, list[float]] = {"aos": [], "tca": [], "los": [], "maxel_deg": []}
    n_ref = 0
    for r in recs:
        sat = EarthSatellite(r.line1, r.line2, r.name, ts)
        tt, ev = sat.find_events(top, t0.to_skyfield(), t0.add_seconds(HOURS * 3600).to_skyfield(), MASK)
        evl = list(ev)
        ref = [tt[k : k + 3] for k in range(len(evl) - 2) if evl[k : k + 3] == [0, 1, 2]]
        mine = [p for p in ours if p.norad_id == r.norad_id]
        n_ref += len(ref)
        for p, trip in zip(mine, ref, strict=False):
            tags = [TimeTag.from_datetime(x.utc_datetime()) for x in trip]
            errs["aos"].append(abs(p.aos.seconds_since(tags[0])))
            errs["tca"].append(abs(p.tca.seconds_since(tags[1])))
            errs["los"].append(abs(p.los.seconds_since(tags[2])))
            alt = (sat - top).at(trip[1]).altaz()[0].degrees
            errs["maxel_deg"].append(abs(alt - math.degrees(p.max_elevation_rad)))

    d = run_dir("week01_validation", ROOT / "results")
    write_run(
        d,
        "REAL DATA",
        {
            "tle_file": "tests/fixtures/orbcomm_2026-12-16.tle",
            "start_utc": START,
            "hours": HOURS,
            "step_s": STEP,
            "site": SITE,
            "mask_deg": MASK,
            "reference": "Skyfield EarthSatellite (.at().frame_xyz_and_velocity(itrs), find_events)",
        },
        {
            "label_note": "Implementation check against Skyfield using real published TLEs",
            "n_sat": len(recs),
            "n_epochs": len(grid),
            "itrs_pos_diff_m": {"max": float(dp.max()), "rms": float(np.sqrt(np.mean(dp**2)))},
            "itrs_vel_diff_mps": {"max": float(dv.max()), "rms": float(np.sqrt(np.mean(dv**2)))},
            "passes": {"ours": len(ours), "skyfield": n_ref},
            "pass_time_diff_s_max": {k: max(v) for k, v in errs.items() if k != "maxel_deg"},
            "max_elevation_diff_deg_max": max(errs["maxel_deg"]),
        },
    )
    print(f"saved -> {d}")


if __name__ == "__main__":
    main()
