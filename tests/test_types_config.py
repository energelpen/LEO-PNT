from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from leo_pnt.core.config import ConstellationConfig, load_constellation, load_site
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import EphemerisSource, Frame, Observation, ObsKind, SatState

ROOT = Path(__file__).resolve().parents[1]


def test_observation_validation_and_immutability() -> None:
    t = TimeTag.from_iso("2026-12-16T00:00:00Z")
    o = Observation(
        t,
        "ORBCOMM FM109",
        "orbcomm",
        ObsKind.DOPPLER,
        1234.5,
        0.5,
        137.5e6,
        "rtl0",
        meta={"elevation_deg": 30.0},
    )
    with pytest.raises(TypeError):
        o.meta["x"] = 1  # type: ignore[index]
    with pytest.raises(ValueError):
        Observation(t, "s", "c", ObsKind.DOPPLER, 1.0, 0.0, 137e6, "rtl0")


def test_satstate_copies_and_freezes() -> None:
    p = np.array([7e6, 0.0, 0.0])
    s = SatState(
        "x", TimeTag.from_iso("2026-12-16T00:00:00Z"), Frame.ITRS, p, [0, 7e3, 0], EphemerisSource.TLE_SGP4
    )
    p[0] = 0.0
    assert s.pos_m[0] == 7e6
    with pytest.raises(ValueError):
        s.pos_m[0] = 1.0
    with pytest.raises(ValueError):
        SatState("x", s.t, Frame.ITRS, [1, 2], [0, 0, 0], EphemerisSource.TLE_SGP4)


def test_orbcomm_config_has_provenance() -> None:
    cfg = load_constellation("orbcomm", ROOT / "configs")
    assert cfg.verified_on == dt.date(2026, 12, 16)
    assert cfg.sources and all(s.url.startswith("https://") for s in cfg.sources)
    assert 137e6 <= cfg.downlink.centre_hz <= 138e6
    assert cfg.tle.group == "orbcomm"


def test_config_requires_sources() -> None:
    with pytest.raises(ValidationError):
        ConstellationConfig.model_validate(
            {
                "name": "x",
                "band": "VHF",
                "downlink": {"low_hz": 1, "high_hz": 2},
                "observables": ["DOPPLER"],
                "tle": {"group": "x"},
                "sources": [],
                "verified_on": "2026-12-16",
            }
        )


def test_site_config() -> None:
    s = load_site(ROOT / "configs" / "site.yaml")
    g = s.geodetic()
    assert g.lat_rad == pytest.approx(np.radians(51.4769))
    assert s.min_elevation_deg == 10.0
