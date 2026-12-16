from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

from leo_pnt.core.time import TimeScale, TimeTag, UtcGrid, tai_minus_utc


def test_tai_minus_utc_known_values() -> None:
    # 37 s since 2017-01-01 (IERS Bulletin C); 36 s during 2016; 10 s at 1972-01-01.
    assert tai_minus_utc(TimeTag.from_iso("2026-12-16T00:00:00Z").mjd) == 37.0
    assert tai_minus_utc(TimeTag.from_iso("2016-06-01T00:00:00Z").mjd) == 36.0
    assert tai_minus_utc(TimeTag.from_iso("1972-01-01T00:00:00Z").mjd) == 10.0


def test_scale_offsets() -> None:
    u = TimeTag.from_iso("2026-12-16T12:00:00Z")
    assert u.to_scale(TimeScale.TAI).seconds_since(u) == pytest.approx(0.0)
    tai = u.to_scale(TimeScale.TAI)
    assert tai.sod - u.sod == pytest.approx(37.0)
    assert u.to_scale(TimeScale.GPS).sod - u.sod == pytest.approx(18.0)
    assert u.to_scale(TimeScale.TT).sod - u.sod == pytest.approx(69.184)


def test_against_astropy() -> None:
    astropy_time = pytest.importorskip("astropy.time")
    u = TimeTag.from_iso("2026-12-16T12:34:56.789Z")
    a = astropy_time.Time("2026-12-16T12:34:56.789", scale="utc")
    for scale, name in [(TimeScale.TAI, "tai"), (TimeScale.TT, "tt")]:
        ours = u.to_scale(scale)
        ref = getattr(a, name)
        ref_mjd = ref.jd1 - 2400000.5 + ref.jd2
        assert (ours.mjd + ours.sod / 86400.0 - ref_mjd) * 86400.0 == pytest.approx(0.0, abs=2e-5)


def test_leap_second_2016() -> None:
    before = TimeTag.from_iso("2016-12-31T23:59:59Z")
    after = TimeTag.from_iso("2017-01-01T00:00:00Z")
    assert after.seconds_since(before) == pytest.approx(2.0)  # 23:59:60 was inserted
    leap = before.add_seconds(1.0)
    assert leap.scale is TimeScale.UTC and leap.sod == pytest.approx(86400.0)


def test_gps_week_tow() -> None:
    # GPS epoch and a known date: 2026-12-16 00:00:00 GPS is week 2449, Wednesday (3 days).
    assert TimeTag.from_gps_week_tow(0, 0.0).mjd == 44244
    g = TimeTag(TimeTag.from_iso("2026-12-16T00:00:00Z").mjd, 0.0, TimeScale.GPS)
    week, tow = g.gps_week_tow()
    assert (week, tow) == (2449, 3 * 86400.0)


def test_rejects_naive_and_bad_sod() -> None:
    with pytest.raises(ValueError):
        TimeTag.from_datetime(dt.datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        TimeTag(60000, -1.0, TimeScale.TAI)


@given(
    st.integers(min_value=45000, max_value=70000),
    st.floats(min_value=0.0, max_value=86399.999, allow_nan=False),
    st.sampled_from(list(TimeScale)),
)
def test_round_trip_all_scales(mjd: int, sod: float, scale: TimeScale) -> None:
    t = TimeTag(mjd, sod, TimeScale.TAI)
    back = t.to_scale(scale).to_scale(TimeScale.TAI)
    assert back.seconds_since(t) == pytest.approx(0.0, abs=1e-6)


@given(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False))
def test_add_seconds_consistent(dt_s: float) -> None:
    t = TimeTag.from_iso("2026-12-16T06:00:00Z")
    assert t.add_seconds(dt_s).seconds_since(t) == pytest.approx(dt_s, abs=1e-6)


def test_utc_grid() -> None:
    g = UtcGrid.build(TimeTag.from_iso("2026-12-16T23:59:00Z"), 120.0, 30.0)
    assert len(g) == 5
    assert ((g.jd + g.fr) - (g.jd[0] + g.fr[0]))[-1] * 86400.0 == pytest.approx(120.0, abs=1e-5)
    assert g.tag(4).iso() == "2026-12-17T00:01:00.000Z"
    with pytest.raises(ValueError, match="leap second"):
        UtcGrid.build(TimeTag.from_iso("2016-12-31T23:59:00Z"), 120.0, 30.0)
