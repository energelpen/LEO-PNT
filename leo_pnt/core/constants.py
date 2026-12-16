"""Physical and geodetic constants (SI units).

Sources:
- WGS-84: NGA.STND.0036 (2014), "Department of Defense World Geodetic System 1984".
- c: SI definition. Earth rotation rate and GM: WGS-84 (GM includes atmosphere).
- J2: EGM96 unnormalised C20 = -J2 (as used by many LEO propagators).
- Time-scale offsets: IAU/BIPM definitions (TT - TAI) and GPS ICD (TAI - GPS).
"""

from __future__ import annotations

from typing import Final

# Speed of light in vacuum [m/s]
C: Final[float] = 299_792_458.0

# WGS-84 ellipsoid
WGS84_A: Final[float] = 6_378_137.0  # semi-major axis [m]
WGS84_F: Final[float] = 1.0 / 298.257223563  # flattening [-]
WGS84_B: Final[float] = WGS84_A * (1.0 - WGS84_F)  # semi-minor axis [m]
WGS84_E2: Final[float] = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared [-]

# Earth rotation rate (WGS-84, nominal mean angular velocity) [rad/s]
OMEGA_E: Final[float] = 7.292115e-5

# Earth gravitational parameter (WGS-84, with atmosphere) [m^3/s^2]
MU_E: Final[float] = 3.986004418e14

# Second zonal harmonic (EGM96, unnormalised) [-]
J2: Final[float] = 1.08262668355e-3

# Time
SECONDS_PER_DAY: Final[float] = 86_400.0
TT_MINUS_TAI_S: Final[float] = 32.184
TAI_MINUS_GPS_S: Final[float] = 19.0
MJD_OFFSET: Final[float] = 2_400_000.5  # JD = MJD + MJD_OFFSET
GPS_EPOCH_MJD: Final[int] = 44_244  # 1980-01-06 00:00:00 GPS
SECONDS_PER_WEEK: Final[float] = 604_800.0
