from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from leo_pnt.core import frames
from leo_pnt.core.constants import WGS84_A, WGS84_B
from leo_pnt.core.time import TimeTag, UtcGrid, timescale


def test_geodetic_known_points() -> None:
    np.testing.assert_allclose(frames.geodetic_to_ecef(0.0, 0.0, 0.0), [WGS84_A, 0, 0], atol=1e-9)
    np.testing.assert_allclose(frames.geodetic_to_ecef(math.pi / 2, 0.0, 0.0), [0, 0, WGS84_B], atol=1e-6)


@given(
    st.floats(min_value=-89.999, max_value=89.999),
    st.floats(min_value=-180.0, max_value=180.0),
    st.floats(min_value=-500.0, max_value=2.0e6),
)
def test_geodetic_round_trip(lat_deg: float, lon_deg: float, h: float) -> None:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    r = frames.geodetic_to_ecef(lat, lon, h)
    lat2, lon2, h2 = frames.ecef_to_geodetic(r)
    assert float(h2) == pytest.approx(h, abs=1e-4)
    assert float(lat2) == pytest.approx(lat, abs=1e-11)
    dlon = (float(lon2) - lon + math.pi) % (2 * math.pi) - math.pi
    assert dlon == pytest.approx(0.0, abs=1e-11)


def test_enu_az_el() -> None:
    lat, lon = math.radians(45.0), math.radians(10.0)
    site = frames.geodetic_to_ecef(lat, lon, 0.0)
    m = frames.ecef_to_enu_matrix(lat, lon)
    np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-15)
    up = site + 1000.0 * m[2]
    north = site + 1000.0 * m[1]
    east = site + 1000.0 * m[0]
    for pt, az_exp, el_exp in [(up, None, 90.0), (north, 0.0, 0.0), (east, 90.0, 0.0)]:
        az, el, rng = frames.enu_to_az_el_range(frames.ecef_to_enu(pt, site, lat, lon))
        assert math.degrees(float(el)) == pytest.approx(el_exp, abs=1e-9)
        assert float(rng) == pytest.approx(1000.0)
        if az_exp is not None:
            assert math.degrees(float(az)) == pytest.approx(az_exp, abs=1e-9)


def test_teme_itrs_round_trip() -> None:
    rng = np.random.default_rng(1)
    r = rng.normal(size=(5, 3)) * 7e6
    v = rng.normal(size=(5, 3)) * 7e3
    jd = np.full(5, 2461390.5)
    fr = np.linspace(0, 1, 5)
    re, ve = frames.teme_to_itrs(r, v, jd, fr)
    r2, v2 = frames.itrs_to_teme(re, ve, jd, fr)
    np.testing.assert_allclose(r2, r, atol=1e-6)
    np.testing.assert_allclose(v2, v, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(re, axis=1), np.linalg.norm(r, axis=1))


def test_gmst_rate_is_sidereal() -> None:
    _, rate = frames.gmst82(2461390.5, 0.0)
    assert float(rate) == pytest.approx(7.2921158553e-5, rel=1e-9)


def test_teme_to_itrs_matches_skyfield() -> None:
    """Our GMST-82 TEME->ITRS vs Skyfield's TEME->GCRS->ITRS chain (no polar motion)."""
    from skyfield.framelib import itrs
    from skyfield.positionlib import ICRF
    from skyfield.sgp4lib import TEME

    grid = UtcGrid.build(TimeTag.from_iso("2026-12-16T00:00:00Z"), 86400.0, 3600.0)
    t = grid.to_skyfield()
    r_teme = np.tile([7.0e6, 1.0e6, 2.0e6], (len(grid), 1))
    v_teme = np.tile([0.0, 7.0e3, 1.0e3], (len(grid), 1))
    re, _ = frames.teme_to_itrs(r_teme, v_teme, t.whole, t.ut1_fraction)
    rot = np.moveaxis(TEME.rotation_at(t), -1, 0)
    r_g = np.einsum("nji,nj->ni", rot, r_teme)
    pos = ICRF(r_g.T / 1.495978707e11, t=t, center=399)
    ref = pos.frame_xyz(itrs).m.T
    assert np.max(np.linalg.norm(re - ref, axis=1)) < 0.05  # metres


def test_gcrs_itrs_round_trip() -> None:
    t = timescale().utc(2026, 12, 16, 0, 0, np.array([0.0, 600.0]))
    r = np.array([[7e6, 1e5, -2e6], [-3e6, 5e6, 4e6]])
    np.testing.assert_allclose(frames.itrs_to_gcrs(frames.gcrs_to_itrs(r, t), t), r, atol=1e-6)


def test_ric_matrix_orthonormal() -> None:
    m = frames.ric_matrix([7e6, 0, 0], [0, 7.5e3, 100.0])
    np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(m @ np.array([7e6, 0, 0]), [7e6, 0, 0], atol=1e-6)
    assert (m @ np.array([0, 7.5e3, 100.0]))[1] > 0  # velocity is along +I
