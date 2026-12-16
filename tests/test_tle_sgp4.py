from __future__ import annotations

import os

import numpy as np
import pytest

from leo_pnt.core.time import TimeTag, UtcGrid, timescale
from leo_pnt.core.types import Frame
from leo_pnt.orbits.sgp4_prop import propagate_itrs, propagate_teme, sat_state
from leo_pnt.orbits.tle import TleCache, TleError, TleRecord, parse_tle_text
from tests.conftest import FIXTURE_TLE


def test_fixture_parses(orbcomm_tles: list[TleRecord]) -> None:
    assert len(orbcomm_tles) == 14
    fm06 = next(r for r in orbcomm_tles if r.name == "ORBCOMM FM06")
    assert fm06.norad_id == 25118
    # Epoch 26349.16258284 = 2026 day 349 (Dec 15) + 0.16258284 d
    assert fm06.epoch.iso() == "2026-12-15T03:54:07.157Z"


def test_bad_checksum_rejected() -> None:
    text = FIXTURE_TLE.read_text().splitlines()
    l1 = text[1][:68] + str((int(text[1][68]) + 1) % 10)
    with pytest.raises(TleError):
        parse_tle_text("\n".join([text[0], l1, text[2]]))


def test_tle_age(orbcomm_tles: list[TleRecord]) -> None:
    r = orbcomm_tles[0]
    assert r.age_days(r.epoch.add_seconds(86400.0)) == pytest.approx(1.0)


def test_sgp4_teme_matches_skyfield(orbcomm_tles: list[TleRecord], t_start: TimeTag) -> None:
    from skyfield.api import EarthSatellite

    grid = UtcGrid.build(t_start, 86400.0, 300.0)
    res = propagate_teme(orbcomm_tles, grid)
    t = grid.to_skyfield()
    for i, rec in enumerate(orbcomm_tles):
        sat = EarthSatellite(rec.line1, rec.line2, rec.name, timescale())
        r_km, _, _ = sat._position_and_velocity_TEME_km(t)
        assert np.max(np.linalg.norm(res.pos_m[i] - r_km.T * 1e3, axis=1)) < 1e-3


def test_sgp4_itrs_matches_skyfield(orbcomm_tles: list[TleRecord], t_start: TimeTag) -> None:
    """Acceptance (Week 1): ITRS positions match Skyfield reference to < 1 m."""
    from skyfield.api import EarthSatellite
    from skyfield.framelib import itrs

    grid = UtcGrid.build(t_start, 86400.0, 60.0)
    res = propagate_itrs(orbcomm_tles, grid)
    assert res.frame is Frame.ITRS and res.pos_m.shape == (14, len(grid), 3)
    t = grid.to_skyfield()
    worst_pos = worst_vel = 0.0
    for i, rec in enumerate(orbcomm_tles):
        p, v = EarthSatellite(rec.line1, rec.line2, rec.name, timescale()).at(t).frame_xyz_and_velocity(itrs)
        worst_pos = max(worst_pos, float(np.max(np.linalg.norm(res.pos_m[i] - p.m.T, axis=1))))
        dv = np.linalg.norm(res.vel_mps[i] - v.m_per_s.T, axis=1)
        worst_vel = max(worst_vel, float(np.max(dv)))
    assert worst_pos < 1.0
    assert worst_vel < 1e-2


def test_sat_state(orbcomm_tles: list[TleRecord], t_start: TimeTag) -> None:
    s = sat_state(orbcomm_tles[0], t_start)
    assert s.frame is Frame.ITRS
    assert 6.9e6 < float(np.linalg.norm(s.pos_m)) < 7.3e6
    assert s.meta["tle_age_days"] > 0


def test_cache_uses_fresh_copy(tmp_path: object, t_start: TimeTag) -> None:
    from pathlib import Path

    calls: list[str] = []
    text = FIXTURE_TLE.read_text()

    def fake(url: str) -> str:
        calls.append(url)
        return text

    cache = TleCache(Path(str(tmp_path)), fetcher=fake)
    e1 = cache.get("orbcomm", now=t_start)
    assert not e1.from_cache and len(e1.records) == 14
    e2 = cache.get("orbcomm", now=t_start.add_seconds(3600.0))
    assert e2.from_cache and e2.fetched_at.iso() == t_start.iso()
    e3 = cache.get("orbcomm", now=t_start.add_seconds(3 * 3600.0))
    assert not e3.from_cache
    assert len(calls) == 2 and "GROUP=orbcomm" in calls[0]


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("LEO_PNT_NETWORK_TESTS") != "1", reason="network disabled")
def test_celestrak_live(tmp_path: object) -> None:
    from pathlib import Path

    e = TleCache(Path(str(tmp_path))).get("orbcomm")
    assert len(e.records) > 0
