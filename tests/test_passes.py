from __future__ import annotations

import math

import pytest
from typer.testing import CliRunner

from leo_pnt.apps.cli import app
from leo_pnt.channel.geometry import predict_passes
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import GeodeticPosition
from leo_pnt.orbits.tle import TleRecord
from tests.conftest import FIXTURE_TLE, ROOT


def _skyfield_passes(
    rec: TleRecord, site: GeodeticPosition, t0: TimeTag, hours: float, mask_deg: float
) -> list[tuple[TimeTag, TimeTag, TimeTag, float]]:
    from skyfield.api import EarthSatellite, wgs84

    from leo_pnt.core.time import timescale

    ts = timescale()
    top = wgs84.latlon(math.degrees(site.lat_rad), math.degrees(site.lon_rad), site.height_m)
    sat = EarthSatellite(rec.line1, rec.line2, rec.name, ts)
    a = t0.to_skyfield()
    b = t0.add_seconds(hours * 3600).to_skyfield()
    times, events = sat.find_events(top, a, b, altitude_degrees=mask_deg)
    out = []
    ev = list(events)
    for k in range(len(ev) - 2):
        if ev[k : k + 3] == [0, 1, 2]:
            tags = [TimeTag.from_datetime(times[k + j].utc_datetime()) for j in range(3)]
            alt = (sat - top).at(times[k + 1]).altaz()[0].degrees
            out.append((tags[0], tags[1], tags[2], float(alt)))
    return out


def test_passes_match_skyfield(
    orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition, t_start: TimeTag
) -> None:
    """Acceptance (Week 1): AOS/TCA/LOS agree with Skyfield's find_events."""
    hours, mask = 24.0, 10.0
    ours = predict_passes(orbcomm_tles, greenwich, t_start, hours * 3600, math.radians(mask))
    n_ref = 0
    for rec in orbcomm_tles:
        ref = _skyfield_passes(rec, greenwich, t_start, hours, mask)
        mine = [p for p in ours if p.norad_id == rec.norad_id]
        assert len(mine) == len(ref), rec.name
        n_ref += len(ref)
        for p, (aos, tca, los, alt) in zip(mine, ref, strict=True):
            assert abs(p.aos.seconds_since(aos)) < 1.0
            assert abs(p.los.seconds_since(los)) < 1.0
            assert abs(p.tca.seconds_since(tca)) < 1.0
            assert math.degrees(p.max_elevation_rad) == pytest.approx(alt, abs=0.01)
            assert p.max_elevation_rad >= math.radians(mask)
            assert 0 < p.max_abs_range_rate_mps < 7.5e3
    assert n_ref > 0 and len(ours) == n_ref


def test_no_passes_for_tiny_window(
    orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition, t_start: TimeTag
) -> None:
    assert predict_passes(orbcomm_tles, greenwich, t_start, 60.0) == []


def test_cli_passes_offline() -> None:
    r = CliRunner().invoke(
        app,
        [
            "passes",
            "--site",
            str(ROOT / "configs" / "site.yaml"),
            "--config-dir",
            str(ROOT / "configs"),
            "--tle-file",
            str(FIXTURE_TLE),
            "--start",
            "2026-12-16T06:00:00Z",
            "--hours",
            "6",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "complete passes" in r.output and "ORBCOMM" in r.output
