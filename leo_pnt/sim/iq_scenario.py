"""End-to-end synthetic Orbcomm IQ from real TLE geometry (brief Section 8.7, Week 3 demo).

For every satellite above the horizon during the window, the truth received carrier is
``f_tx * (1 - rho_dot / c)`` with the light-time/Sagnac range rate of
:func:`~leo_pnt.channel.doppler.range_rate`, and its C/N0 follows the link budget with a
(simulated) antenna pattern. Transmit frequencies are a **synthetic channel plan** (the real
per-channel frequencies are listed as unverified in ``configs/constellations/orbcomm.yaml``).
The result is a :class:`~leo_pnt.sdr.capture.SyntheticSource` plus a truth table.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from leo_pnt.antennas.patterns import AntennaPattern
from leo_pnt.channel.doppler import doppler_hz, range_rate
from leo_pnt.channel.link_budget import LinkParams, cn0_dbhz
from leo_pnt.core.frames import ecef_to_enu, enu_to_az_el_range, geodetic_to_ecef
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import GeodeticPosition
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import TleRecord
from leo_pnt.sdr.capture import SyntheticSource
from leo_pnt.sim.iq_sim import IQGenerator, IQSpec

F64 = NDArray[np.float64]


@dataclass
class EmitterTruth:
    sat_id: str
    offset_hz: float  # transmit frequency minus the tuned centre
    f_tx_hz: float
    t_s: F64  # seconds from the scene start
    doppler_hz: F64
    el_deg: F64
    cn0_dbhz: F64

    def f_rx_hz(self, t_s: F64) -> F64:
        out: F64 = self.f_tx_hz + np.interp(t_s, self.t_s, self.doppler_hz)
        return out


@dataclass
class OrbcommScene:
    start: TimeTag
    duration_s: float
    fs_hz: float
    center_hz: float
    emitters: list[EmitterTruth]
    source: SyntheticSource
    meta: dict[str, object] = field(default_factory=dict)


def build_orbcomm_scene(
    records: Sequence[TleRecord],
    site: GeodeticPosition,
    start: TimeTag,
    duration_s: float,
    pattern: AntennaPattern,
    link: LinkParams,
    fs_hz: float = 153600.0,
    center_hz: float = 137.5e6,
    channel_spacing_hz: float = 25e3,
    min_el_deg: float = 0.0,
    seed: int = 0,
    margin_s: float = 30.0,
    modulation: str = "sdpsk",
    symbol_rate: float = 4800.0,
    rolloff: float = 0.4,
    tx_freqs_hz: dict[str, float] | None = None,
) -> OrbcommScene:
    """Synthetic scene; ``tx_freqs_hz`` (sat name -> carrier) fixes each emitter's carrier
    instead of the evenly spaced synthetic channel plan, and limits the scene to those satellites.
    ``modulation``/``symbol_rate``/``rolloff`` select the waveform (e.g. Meteor LRPT QPSK)."""
    pad = margin_s
    grid = UtcGrid.build(start.add_seconds(-pad), duration_s + 2 * pad, 1.0)
    prop = propagate_itrs(records, grid)
    r0 = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    az, el, rng = enu_to_az_el_range(ecef_to_enu(prop.pos_m, r0, site.lat_rad, site.lon_rad))
    el_deg, az_deg = np.degrees(el), np.degrees(az)
    t = grid.t_s - pad
    inside = (t >= 0) & (t <= duration_s)
    vis = [i for i in range(len(prop.sat_ids)) if np.any(el_deg[i, inside] > min_el_deg)]
    if tx_freqs_hz is not None:
        vis = [i for i in vis if prop.sat_ids[i] in tx_freqs_hz]
    n = len(vis)
    span = (n - 1) * channel_spacing_hz
    if tx_freqs_hz is None and span / 2 + 10e3 > fs_hz / 2:
        raise ValueError(f"{n} channels at {channel_spacing_hz} Hz do not fit in fs={fs_hz}")
    gens, offs, profs, truth = [], [], [], []
    for k, i in enumerate(vis):
        if tx_freqs_hz is not None:
            f_tx = tx_freqs_hz[prop.sat_ids[i]]
            off = f_tx - center_hz
            if abs(off) + symbol_rate * (1 + rolloff) / 2 > fs_hz / 2:
                raise ValueError(f"{prop.sat_ids[i]} at {f_tx} Hz is outside the sampled band")
        else:
            off = -span / 2 + k * channel_spacing_hz
            f_tx = center_hz + off
        rr = range_rate(prop.pos_m[i], prop.vel_mps[i], np.broadcast_to(r0, prop.pos_m[i].shape))
        dop = doppler_hz(rr.rho_dot_mps, f_tx)
        c = cn0_dbhz(rng[i], el_deg[i], az_deg[i], pattern, link)
        c = np.where(el_deg[i] > 0.0, c, -60.0)  # below the horizon: nothing
        spec = IQSpec(
            fs_hz=fs_hz,
            duration_s=duration_s,
            modulation=modulation,
            symbol_rate=symbol_rate,
            rolloff=rolloff,
            seed=seed + 1 + k,
            add_noise=False,
        )
        gens.append(IQGenerator(spec, t, dop))
        offs.append(off)
        profs.append((t, c))
        truth.append(EmitterTruth(prop.sat_ids[i], off, f_tx, t, dop, el_deg[i], c))
    src = SyntheticSource(gens, offs, center_hz, start, t0_s=0.0, seed=seed, cn0_profiles=profs)
    meta: dict[str, object] = {
        "channel_plan": "configured carriers"
        if tx_freqs_hz
        else "synthetic (real channel frequencies unverified)",
        "modulation": modulation,
        "link": link.name,
        "antenna": pattern.name,
        "n_emitters": n,
        "max_el_deg": {e.sat_id: float(np.max(e.el_deg)) for e in truth},
        "peak_cn0_dbhz": {e.sat_id: float(np.max(e.cn0_dbhz)) for e in truth},
    }
    return OrbcommScene(start, duration_s, fs_hz, center_hz, truth, src, meta)


def best_window(
    records: Sequence[TleRecord],
    site: GeodeticPosition,
    start: TimeTag,
    hours: float,
    duration_s: float,
    min_el: float = 30.0,
) -> TimeTag:
    """Start of the first ``duration_s`` window centred on a pass culminating above ``min_el``."""
    from leo_pnt.channel.geometry import predict_passes

    passes = predict_passes(records, site, start, hours * 3600, math.radians(10.0))
    for p in sorted(passes, key=lambda q: q.tca.seconds_since(start)):
        if math.degrees(p.max_elevation_rad) >= min_el:
            return p.tca.add_seconds(-duration_s / 2)
    raise ValueError("no pass above the elevation threshold in the window")


def tle_doppler_predictor(
    record: TleRecord,
    site: GeodeticPosition,
    start: TimeTag,
    duration_s: float,
    f_tx_hz: float,
    step_s: float = 1.0,
) -> tuple[F64, F64, F64]:
    """Predicted (t_s, Doppler [Hz], Doppler rate [Hz/s]) for one satellite from its TLE."""
    grid = UtcGrid.build(start.add_seconds(-5.0), duration_s + 10.0, step_s)
    prop = propagate_itrs([record], grid)
    r0 = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    rr = range_rate(prop.pos_m[0], prop.vel_mps[0], np.broadcast_to(r0, prop.pos_m[0].shape))
    t = grid.t_s - 5.0
    d = doppler_hz(rr.rho_dot_mps, f_tx_hz)
    return t, d, np.gradient(d, t)


def predictor(t: F64, dop: F64, rate: F64) -> Callable[[float], tuple[float, float]]:
    def f(ts: float) -> tuple[float, float]:
        return float(np.interp(ts, t, dop)), float(np.interp(ts, t, rate))

    return f
