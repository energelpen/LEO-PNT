"""First-order ionosphere for SoP Doppler and GNSS pseudoranges (brief Section 6).

Group delay ``I = 40.3 * STEC / f^2`` [m] (STEC in electrons/m^2). Code ranges are delayed by
``+I``; carrier phase is advanced, so a carrier-derived range rate sees ``-dI/dt``:

    DOPPLER          h += +(f/c) * dI/dt
    PSEUDORANGE_RATE h += -dI/dt
    PSEUDORANGE      h += +I

STEC model (thin shell): ``STEC = frac(h_sat) * VTEC(local time) * M(el)``, with the
single-layer mapping function ``M = 1/sqrt(1 - (R cos el / (R + h_shell))^2)`` and ``frac`` the
fraction of the vertical content below the satellite (1 for GNSS; an ASSUMPTION of 0.85 for a
~750 km LEO orbit, i.e. the topside above the satellite is excluded).

The VTEC model is a deliberately simple diurnal cosine (night floor, afternoon peak). It stands
in for PyIRI / IGS IONEX / GNSS-derived TEC until those are wired in; values are parameters,
not measurements. Strong evening equatorial scintillation and plasma bubbles (relevant for
low-latitude sites) are not represented by this smooth model; see ``sim/iq_sim.py`` for the
amplitude/phase scintillation used at signal level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import C

F64 = NDArray[np.float64]
R_E = 6371e3
K_IONO = 40.3  # m^3/s^2
TECU = 1e16


@dataclass(frozen=True)
class IonoModel:
    vtec_night_tecu: float = 5.0
    vtec_day_tecu: float = 25.0
    peak_local_hour: float = 14.0
    shell_height_m: float = 350e3
    leo_fraction: float = 0.85  # fraction of VTEC below a ~750 km satellite (ASSUMPTION)
    leo_altitude_threshold_m: float = 2000e3  # satellites below this get leo_fraction

    def vtec_tecu(self, utc_hours: F64, lon_rad: float) -> F64:
        lt = (np.asarray(utc_hours) + np.degrees(lon_rad) / 15.0) % 24.0
        out: F64 = self.vtec_night_tecu + (self.vtec_day_tecu - self.vtec_night_tecu) * 0.5 * (
            1 + np.cos(2 * np.pi * (lt - self.peak_local_hour) / 24.0)
        )
        return out

    def mapping(self, el_rad: F64) -> F64:
        x = R_E * np.cos(el_rad) / (R_E + self.shell_height_m)
        out: F64 = 1.0 / np.sqrt(1.0 - x**2)
        return out

    def stec_tecu(self, r_sat: F64, r_rx: F64, utc_hours: F64, lon_rad: float) -> F64:
        """Slant TEC [TECU] for rows of satellite and receiver ECEF positions."""
        los = r_sat - r_rx
        rng = np.linalg.norm(los, axis=-1)
        up = r_rx / np.linalg.norm(r_rx, axis=-1, keepdims=True)
        el = np.arcsin(np.clip(np.sum(los * up, axis=-1) / rng, -1, 1))
        h_sat = np.linalg.norm(r_sat, axis=-1) - R_E
        frac = np.where(h_sat < self.leo_altitude_threshold_m, self.leo_fraction, 1.0)
        out: F64 = frac * self.vtec_tecu(utc_hours, lon_rad) * self.mapping(np.maximum(el, 0.0))
        return out

    def delay_and_rate(
        self,
        r_sat: F64,
        v_sat: F64,
        r_rx: F64,
        utc_hours: F64,
        lon_rad: float,
        carrier_hz: F64,
        dt: float = 0.5,
    ) -> tuple[F64, F64]:
        """Group delay I [m] and its rate dI/dt [m/s] at each row (central difference in time)."""
        h = dt / 3600.0
        s0 = self.stec_tecu(r_sat, r_rx, utc_hours, lon_rad)
        sp = self.stec_tecu(r_sat + v_sat * dt, r_rx, utc_hours + h, lon_rad)
        sm = self.stec_tecu(r_sat - v_sat * dt, r_rx, utc_hours - h, lon_rad)
        k = K_IONO * TECU / np.asarray(carrier_hz) ** 2
        return k * s0, k * (sp - sm) / (2 * dt)


def doppler_iono_hz(rate_m_s: F64, carrier_hz: F64) -> F64:
    """Doppler contribution of the ionosphere: +(f/c) dI/dt."""
    out: F64 = np.asarray(carrier_hz) / C * rate_m_s
    return out
