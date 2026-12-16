from __future__ import annotations

from pathlib import Path

import pytest

from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import GeodeticPosition
from leo_pnt.orbits.tle import TleRecord, load_tle_file

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_TLE = ROOT / "tests" / "fixtures" / "orbcomm_2026-12-16.tle"


@pytest.fixture(scope="session")
def orbcomm_tles() -> list[TleRecord]:
    return load_tle_file(FIXTURE_TLE)


@pytest.fixture(scope="session")
def t_start() -> TimeTag:
    return TimeTag.from_iso("2026-12-16T06:00:00Z")


@pytest.fixture(scope="session")
def greenwich() -> GeodeticPosition:
    return GeodeticPosition.from_degrees(51.4769, -0.0005, 46.0)
