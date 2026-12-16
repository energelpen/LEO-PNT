"""Typed data model shared by every module (brief Section 5).

Every position/velocity carries its :class:`Frame`; every epoch is a
:class:`~leo_pnt.core.time.TimeTag` carrying its time scale. Units are SI.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.time import TimeTag

F64 = NDArray[np.float64]


class Frame(StrEnum):
    TEME = "TEME"
    GCRS = "GCRS"  # ECI
    ITRS = "ITRS"  # ECEF
    ENU = "ENU"
    RIC = "RIC"


class ObsKind(StrEnum):
    DOPPLER = "DOPPLER"  # Hz
    DOPPLER_RATE = "DOPPLER_RATE"  # Hz/s
    CARRIER_PHASE = "CARRIER_PHASE"  # cycles
    PSEUDORANGE = "PSEUDORANGE"  # m
    PSEUDORANGE_RATE = "PSEUDORANGE_RATE"  # m/s
    TDOA = "TDOA"  # s


class EphemerisSource(StrEnum):
    TLE_SGP4 = "TLE_SGP4"
    BROADCAST = "BROADCAST"
    NUMERICAL = "NUMERICAL"
    TABULATED = "TABULATED"
    SIMULATED_TRUTH = "SIMULATED_TRUTH"


_EMPTY: Mapping[str, Any] = MappingProxyType({})


def _vec3(x: Any, name: str) -> F64:
    a = np.array(x, dtype=np.float64)  # copy, so frozen instances do not alias caller data
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 3-vector, got shape {a.shape}")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Observation:
    """One measurement from any source (live SDR, recording, simulation...)."""

    t_rx: TimeTag
    sat_id: str
    constellation: str
    kind: ObsKind
    value: float
    sigma: float
    carrier_hz: float
    frontend_id: str
    cn0_dbhz: float | None = None
    meta: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError("value must be finite")
        if not (self.sigma > 0.0 and math.isfinite(self.sigma)):
            raise ValueError("sigma must be positive and finite")
        if self.carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))


@dataclass(frozen=True)
class SatState:
    """Satellite position/velocity at an epoch, in an explicit frame."""

    sat_id: str
    t: TimeTag
    frame: Frame
    pos_m: F64
    vel_mps: F64
    source: EphemerisSource
    cov: F64 | None = None  # 6x6 [m, m/s] in ``frame`` (or RIC if stated in meta)
    meta: Mapping[str, Any] = field(default_factory=lambda: _EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos_m", _vec3(self.pos_m, "pos_m"))
        object.__setattr__(self, "vel_mps", _vec3(self.vel_mps, "vel_mps"))
        if self.cov is not None:
            c = np.array(self.cov, dtype=np.float64)
            if c.shape != (6, 6):
                raise ValueError("cov must be 6x6")
            c.setflags(write=False)
            object.__setattr__(self, "cov", c)
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))


@dataclass(frozen=True)
class ReceiverState:
    t: TimeTag
    frame: Frame
    pos_m: F64
    vel_mps: F64
    clock_bias_s: float = 0.0
    clock_drift: float = 0.0  # fractional frequency [s/s]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos_m", _vec3(self.pos_m, "pos_m"))
        object.__setattr__(self, "vel_mps", _vec3(self.vel_mps, "vel_mps"))


@dataclass(frozen=True)
class GeodeticPosition:
    """WGS-84 geodetic position (angles in radians, ellipsoidal height in metres)."""

    lat_rad: float
    lon_rad: float
    height_m: float

    def __post_init__(self) -> None:
        if not -math.pi / 2 <= self.lat_rad <= math.pi / 2:
            raise ValueError("latitude out of range")

    @classmethod
    def from_degrees(cls, lat_deg: float, lon_deg: float, height_m: float) -> GeodeticPosition:
        return cls(math.radians(lat_deg), math.radians(lon_deg), height_m)


@dataclass(frozen=True)
class PassInfo:
    """A predicted pass of one satellite over one site (angles in radians)."""

    sat_id: str
    norad_id: int
    constellation: str
    aos: TimeTag
    tca: TimeTag  # time of maximum elevation (closest approach)
    los: TimeTag
    max_elevation_rad: float
    aos_azimuth_rad: float
    los_azimuth_rad: float
    min_elevation_rad: float  # mask used
    max_abs_range_rate_mps: float
    tle_age_days: float  # TLE epoch age at TCA

    @property
    def duration_s(self) -> float:
        return self.los.seconds_since(self.aos)
