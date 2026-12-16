"""Time scales and time tags.

A :class:`TimeTag` is an epoch expressed in one explicit time scale (UTC, TAI, GPS, TT)
as an integer Modified Julian Day plus seconds of that day, which keeps sub-microsecond
precision. Conversions between scales use Skyfield's built-in leap-second table
(``load.timescale(builtin=True)``) so they work offline.

UTC days containing a leap second have 86401 s; ``sod`` may therefore reach 86400.x in UTC.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import (
    GPS_EPOCH_MJD,
    MJD_OFFSET,
    SECONDS_PER_DAY,
    SECONDS_PER_WEEK,
    TAI_MINUS_GPS_S,
    TT_MINUS_TAI_S,
)

_MJD_UNIX_EPOCH = 40_587  # 1970-01-01


class TimeScale(StrEnum):
    UTC = "UTC"
    TAI = "TAI"
    GPS = "GPS"
    TT = "TT"


@lru_cache(maxsize=1)
def timescale() -> Any:
    """Skyfield timescale with built-in (offline) leap-second and Delta-T tables."""
    from skyfield.api import load

    return load.timescale(builtin=True)


def tai_minus_utc(mjd_utc: int) -> float:
    """TAI - UTC [s] in effect at 00:00 UTC of the given UTC day (from Skyfield's table)."""
    ts = timescale()
    date = _mjd_to_date(mjd_utc)
    t = ts.utc(date.year, date.month, date.day)
    # Skyfield stores TAI as whole + fraction; UTC JD at midnight is exact.
    tai_jd = float(t.whole) - MJD_OFFSET + float(t.tai_fraction)
    return round((tai_jd - mjd_utc) * SECONDS_PER_DAY, 3)


def _mjd_to_date(mjd: int) -> _dt.date:
    return _dt.date(1970, 1, 1) + _dt.timedelta(days=mjd - _MJD_UNIX_EPOCH)


def _date_to_mjd(d: _dt.date) -> int:
    return (d - _dt.date(1970, 1, 1)).days + _MJD_UNIX_EPOCH


@dataclass(frozen=True, order=False)
class TimeTag:
    """Epoch in an explicit time scale.

    Attributes:
        mjd: integer Modified Julian Day in ``scale``.
        sod: seconds of day in ``scale`` (0 <= sod < 86400, or < 86401 on a UTC leap day).
        scale: time scale.
        sigma_s: 1-sigma uncertainty of the tag [s] (e.g. NTP vs GNSS-disciplined capture).
    """

    mjd: int
    sod: float
    scale: TimeScale
    sigma_s: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.sod) or self.sod < 0.0 or self.sod >= SECONDS_PER_DAY + 1.0:
            raise ValueError(f"sod out of range: {self.sod}")
        if self.sigma_s < 0.0:
            raise ValueError("sigma_s must be >= 0")

    # ---- constructors -------------------------------------------------------------------
    @classmethod
    def from_datetime(cls, dt: _dt.datetime, sigma_s: float = 0.0) -> TimeTag:
        """UTC TimeTag from a timezone-aware datetime (naive datetimes are rejected)."""
        if dt.tzinfo is None:
            raise ValueError("datetime must be timezone-aware")
        u = dt.astimezone(_dt.UTC)
        sod = u.hour * 3600 + u.minute * 60 + u.second + u.microsecond * 1e-6
        return cls(_date_to_mjd(u.date()), float(sod), TimeScale.UTC, sigma_s)

    @classmethod
    def from_iso(cls, text: str, sigma_s: float = 0.0) -> TimeTag:
        """UTC TimeTag from ISO-8601 text; a missing offset is taken as UTC."""
        dt = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.UTC)
        return cls.from_datetime(dt, sigma_s)

    @classmethod
    def now(cls) -> TimeTag:
        return cls.from_datetime(_dt.datetime.now(_dt.UTC))

    # ---- conversions --------------------------------------------------------------------
    def _tai_seconds_since_mjd0(self) -> tuple[int, float]:
        """Return (mjd_tai_day, seconds) such that TAI = mjd_tai_day + seconds/86400."""
        if self.scale is TimeScale.TAI:
            return self.mjd, self.sod
        if self.scale is TimeScale.TT:
            return self.mjd, self.sod - TT_MINUS_TAI_S
        if self.scale is TimeScale.GPS:
            return self.mjd, self.sod + TAI_MINUS_GPS_S
        # UTC: TAI-UTC is constant within a UTC day except across the inserted second,
        # whose own offset is defined by the value in effect at the start of that day.
        return self.mjd, self.sod + tai_minus_utc(self.mjd)

    def to_scale(self, scale: TimeScale) -> TimeTag:
        if scale is self.scale:
            return self
        day, sec = self._tai_seconds_since_mjd0()
        if scale is TimeScale.TAI:
            return _normalise(day, sec, scale, self.sigma_s)
        if scale is TimeScale.TT:
            return _normalise(day, sec + TT_MINUS_TAI_S, scale, self.sigma_s)
        if scale is TimeScale.GPS:
            return _normalise(day, sec - TAI_MINUS_GPS_S, scale, self.sigma_s)
        # -> UTC: try the offset of the candidate day and the previous one.
        day_n, sec_n = _carry(day, sec)
        for cand in (day_n, day_n - 1, day_n + 1):
            off = tai_minus_utc(cand)
            utc_sec = (day_n - cand) * SECONDS_PER_DAY + sec_n - off
            next_off = tai_minus_utc(cand + 1)
            day_len = SECONDS_PER_DAY + (next_off - off)
            if 0.0 <= utc_sec < day_len:
                return TimeTag(cand, utc_sec, TimeScale.UTC, self.sigma_s)
        raise ValueError("could not convert to UTC")  # pragma: no cover

    def to_datetime(self) -> _dt.datetime:
        """Timezone-aware UTC datetime (microsecond resolution; a leap second maps to :59.999999)."""
        u = self.to_scale(TimeScale.UTC)
        sod = min(u.sod, SECONDS_PER_DAY - 1e-6)
        base = _dt.datetime.combine(_mjd_to_date(u.mjd), _dt.time(), tzinfo=_dt.UTC)
        return base + _dt.timedelta(microseconds=round(sod * 1e6))

    def to_skyfield(self) -> Any:
        """Skyfield ``Time`` for this epoch."""
        day, sec = self._tai_seconds_since_mjd0()
        return timescale().tai_jd(day + MJD_OFFSET, sec / SECONDS_PER_DAY)

    def jd_split(self) -> tuple[float, float]:
        """(jd_whole, day_fraction) in this tag's own scale; jd_whole ends in .5."""
        return self.mjd + MJD_OFFSET, self.sod / SECONDS_PER_DAY

    # ---- arithmetic ---------------------------------------------------------------------
    def add_seconds(self, dt_s: float) -> TimeTag:
        """Add elapsed SI seconds (leap-second aware for UTC tags)."""
        if self.scale is TimeScale.UTC:
            return self.to_scale(TimeScale.TAI).add_seconds(dt_s).to_scale(TimeScale.UTC)
        return _normalise(self.mjd, self.sod + dt_s, self.scale, self.sigma_s)

    def seconds_since(self, other: TimeTag) -> float:
        """Elapsed SI seconds ``self - other`` (any scales)."""
        a_day, a_sec = self._tai_seconds_since_mjd0()
        b_day, b_sec = other._tai_seconds_since_mjd0()
        return (a_day - b_day) * SECONDS_PER_DAY + (a_sec - b_sec)

    def gps_week_tow(self) -> tuple[int, float]:
        """GPS week number (not rolled over) and time of week [s]."""
        g = self.to_scale(TimeScale.GPS)
        total = (g.mjd - GPS_EPOCH_MJD) * SECONDS_PER_DAY + g.sod
        week = int(total // SECONDS_PER_WEEK)
        return week, total - week * SECONDS_PER_WEEK

    @classmethod
    def from_gps_week_tow(cls, week: int, tow: float) -> TimeTag:
        return _normalise(GPS_EPOCH_MJD, week * SECONDS_PER_WEEK + tow, TimeScale.GPS, 0.0)

    def iso(self) -> str:
        """ISO-8601 UTC text with a 'Z' suffix (millisecond resolution)."""
        return self.to_datetime().isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _carry(day: int, sec: float) -> tuple[int, float]:
    extra = math.floor(sec / SECONDS_PER_DAY)
    return day + extra, sec - extra * SECONDS_PER_DAY


def _normalise(day: int, sec: float, scale: TimeScale, sigma_s: float) -> TimeTag:
    d, s = _carry(day, sec)
    return TimeTag(d, s, scale, sigma_s)


@dataclass(frozen=True)
class UtcGrid:
    """Grid of epochs (seconds after ``start``), kept as UTC Julian date split for SGP4.

    Usually uniform (``build``); ``from_offsets`` allows arbitrary increasing offsets
    (``step_s`` is then NaN). No leap second may fall inside the grid (checked).
    """

    start: TimeTag
    step_s: float
    jd: NDArray[np.float64]
    fr: NDArray[np.float64]
    t_s: NDArray[np.float64]

    @classmethod
    def build(cls, start: TimeTag, duration_s: float, step_s: float) -> UtcGrid:
        if step_s <= 0 or duration_s < 0:
            raise ValueError("step must be > 0 and duration >= 0")
        n = math.floor(duration_s / step_s + 1e-9) + 1
        return cls._make(start, np.arange(n, dtype=np.float64) * step_s, step_s)

    @classmethod
    def from_offsets(cls, start: TimeTag, offsets_s: NDArray[np.float64]) -> UtcGrid:
        offs = np.asarray(offsets_s, dtype=np.float64)
        if offs.ndim != 1 or offs.size == 0:
            raise ValueError("offsets must be a non-empty 1-D array")
        return cls._make(start, offs, float("nan"))

    @classmethod
    def _make(cls, start: TimeTag, offs: NDArray[np.float64], step_s: float) -> UtcGrid:
        s = start.to_scale(TimeScale.UTC)
        for o in (float(np.min(offs)), float(np.max(offs))):
            end_mjd = s.mjd + math.floor((s.sod + o) / SECONDS_PER_DAY)
            if tai_minus_utc(end_mjd) != tai_minus_utc(s.mjd):
                raise ValueError("leap second inside UtcGrid span is not supported")
        jd0, fr0 = s.jd_split()
        fr = fr0 + offs / SECONDS_PER_DAY
        whole = np.floor(fr)
        return cls(s, step_s, np.full(offs.size, jd0) + whole, fr - whole, offs)

    def __len__(self) -> int:
        return int(self.jd.size)

    def offsets_s(self) -> NDArray[np.float64]:
        return self.t_s

    def tag(self, i: int) -> TimeTag:
        return self.start.add_seconds(float(self.t_s[i]))

    def to_skyfield(self) -> Any:
        """Skyfield ``Time`` array for the grid."""
        d = self.start.to_datetime()
        return timescale().utc(
            d.year,
            d.month,
            d.day,
            d.hour,
            d.minute,
            d.second + d.microsecond * 1e-6 + self.offsets_s(),
        )
