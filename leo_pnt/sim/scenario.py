"""Scenario definitions (YAML) and builders for simulation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from leo_pnt.core.config import load_site
from leo_pnt.core.frames import geodetic_to_ecef
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import GeodeticPosition, ObsKind
from leo_pnt.orbits.provider import EphemerisSet, TleEphemerisSet
from leo_pnt.orbits.tle import TleCache, filter_records, load_tle_file
from leo_pnt.orbits.walker import WalkerConstellation, WalkerShell
from leo_pnt.sim.measurement_sim import ReceiverTruth, SignalGroup


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ShellCfg(_M):
    inclination_deg: float
    total: int
    planes: int
    phasing: int
    altitude_km: float
    pattern: Literal["delta", "star"] = "delta"
    raan_offset_deg: float = 0.0
    phase_offset_deg: float = 0.0


class OutageCfg(_M):
    """No observations of the group in [start_s, start_s + duration_s) (jamming, blockage)."""

    start_s: float
    duration_s: float


class SpoofCfg(_M):
    """Consistent spoofing of the group: its observables are those of a false receiver that is
    dragged away from the true position at ``drag_mps`` towards ``azimuth_deg`` from ``start_s``."""

    start_s: float
    drag_mps: float = 1.0
    azimuth_deg: float = 90.0


class GroupCfg(_M):
    name: str
    carrier_hz: float
    kinds: list[ObsKind]
    sigma: dict[ObsKind, float]
    frontend: str = "rf0"
    min_elevation_deg: float = 10.0
    tle_file: str | None = None
    tle_group: str | None = None
    name_prefix: str | None = None
    walker: list[ShellCfg] | None = None
    rinex_nav: str | None = None
    sat_freq_offset_sigma: float = 0.0  # fractional, truth draw per satellite (fixed per scenario seed)
    # residual pseudorange error (iono/tropo/multipath/broadcast orbit+clock) not modelled by the
    # filter: first-order Gauss-Markov per satellite, truth only (Week 10)
    pr_gm_sigma_m: float = 0.0
    pr_gm_tau_s: float = 600.0
    outages: list[OutageCfg] = Field(default_factory=list)
    spoof: SpoofCfg | None = None
    # loose coupling: the group's rows are replaced by position fixes of a separate receiver,
    # available when >= loose_min_sats of its satellites are tracked; fix error = Gauss-Markov per
    # ENU axis (truth) and the filter treats it as white with the same sigma (Week 10)
    loose: bool = False
    loose_sigma_h_m: float = 2.5
    loose_sigma_v_m: float = 5.0
    loose_tau_s: float = 300.0
    loose_min_sats: int = 4


class ReceiverCfg(_M):
    clock_drift: float = 0.0  # fractional frequency offset (truth)
    clock_bias_s: float = 0.0
    lo_offsets: dict[str, float] = Field(default_factory=dict)


class EstimatorCfg(_M):
    type: Literal["batch", "ekf", "rts"] = "batch"
    init_horizontal_sigma_m: float = 20_000.0
    init_vertical_sigma_m: float = 0.0
    estimate_sat_freq: bool = False
    sat_freq_prior_sigma: float = 1e-8
    height_constraint_sigma_m: float | None = None
    # EKF / RTS (Week 5)
    oscillator: str = "TCXO"  # truth clock model per front end and filter process noise (sim/clocks.py)
    motion: Literal["static", "cv"] = "static"
    sat_freq_rw_psd: float = 0.0  # [m^2/s^3] random walk of each satellite offset state in the filter
    nis_gate_p: float = 0.0  # per-row NIS gate probability; 0 disables (Monte Carlo consistency runs)
    init_clock_bias_sigma_s: float = 1e-4
    # EKF v2 (Week 6)
    orbit_states: bool = False  # RIC/CW orbit-error states for TLE-based groups
    iono_correction: bool = False  # apply the ionosphere model (truth_errors.iono_model) in the filter
    iono_scale_state: bool = False  # estimate the model's relative error
    # integrity (Week 8)
    fde_p_fa: float = 0.0  # innovation chi-square false-alarm probability; 0 disables FDE and PLs
    fde_max_exclusions: int = 2
    pl_p_md: float = 1e-3
    pl_p_ff: float = 1e-7
    # GNSS/LEO consistency monitor (Week 10)
    consistency_frontend: str | None = None
    consistency_window: int = 30
    consistency_p_fa: float = 1e-3
    # barometric height aiding: truth error = bias (Gauss-Markov) + white noise (Week 10)
    baro_sigma_m: float | None = None  # white noise per reading
    baro_bias_sigma_m: float = 2.0
    baro_bias_tau_s: float = 3600.0


class IonoCfg(_M):
    vtec_night_tecu: float = 5.0
    vtec_day_tecu: float = 25.0
    peak_local_hour: float = 14.0
    leo_fraction: float = 0.85


class FaultCfg(_M):
    """A measurement fault injected into the truth (Doppler rows of one satellite)."""

    sat_id: str
    start_s: float
    duration_s: float
    bias_hz: float = 0.0  # step
    ramp_hz_s: float = 0.0  # plus a ramp from start_s


class TruthErrorsCfg(_M):
    """Error sources in the simulated truth that the estimator may or may not model."""

    orbit_error: bool = False  # TLE-based groups: true orbit = TLE orbit + CW error drawn per run
    tle_age_days: float = 1.0
    sigma_r_m: float = 100.0
    sigma_i0_m: float = 1000.0
    sigma_c_m: float = 300.0
    in_track_growth_m_per_day: float = 1500.0
    iono: bool = False
    iono_model: IonoCfg = IonoCfg()
    iono_scale_sigma: float = 0.3  # truth VTEC = model x (1 + N(0, sigma)) per run
    faults: list[FaultCfg] = Field(default_factory=list)


class MonteCarloCfg(_M):
    runs: int = 100
    seed: int = 1
    workers: int = 1


class ScenarioConfig(_M):
    name: str
    label: Literal["SIMULATED"] = "SIMULATED"
    start_utc: str
    duration_s: float
    rate_hz: float = 1.0
    site: str
    receiver: ReceiverCfg = ReceiverCfg()
    groups: list[GroupCfg]
    estimator: EstimatorCfg = EstimatorCfg()
    truth_errors: TruthErrorsCfg = TruthErrorsCfg()
    monte_carlo: MonteCarloCfg = MonteCarloCfg()
    notes: str = ""


def load_scenario(path: str | Path) -> ScenarioConfig:
    import yaml

    return ScenarioConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _resolve(p: str, root: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def group_ephemeris(g: GroupCfg, start: TimeTag, root: Path) -> EphemerisSet:
    if g.tle_file:
        return TleEphemerisSet.from_records(
            filter_records(load_tle_file(_resolve(g.tle_file, root)), g.name_prefix)
        )
    if g.tle_group:
        return TleEphemerisSet.from_records(
            filter_records(TleCache(root / "data" / "tle").get(g.tle_group).records, g.name_prefix)
        )
    if g.walker:
        shells = [
            WalkerShell(
                s.inclination_deg,
                s.total,
                s.planes,
                s.phasing,
                s.altitude_km * 1e3,
                s.pattern,
                s.raan_offset_deg,
                s.phase_offset_deg,
            )
            for s in g.walker
        ]
        return WalkerConstellation.from_shells(shells, start)
    if g.rinex_nav:
        from leo_pnt.sensors.gnss import BroadcastEphemerisSet, read_rinex3_nav

        return BroadcastEphemerisSet.from_records(read_rinex3_nav(_resolve(g.rinex_nav, root)))
    raise ValueError(f"group {g.name}: no orbit source")


def build(
    cfg: ScenarioConfig, root: Path
) -> tuple[UtcGrid, list[SignalGroup], GeodeticPosition, ReceiverTruth]:
    start = TimeTag.from_iso(cfg.start_utc)
    grid = UtcGrid.build(start, cfg.duration_s, 1.0 / cfg.rate_hz)
    site_cfg = load_site(_resolve(cfg.site, root))
    site = site_cfg.geodetic()
    groups = [
        SignalGroup(
            g.name,
            group_ephemeris(g, start, root),
            g.carrier_hz,
            tuple(g.kinds),
            dict(g.sigma),
            g.frontend,
            float(np.deg2rad(g.min_elevation_deg)),
        )
        for g in cfg.groups
    ]
    ecef = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    rx = ReceiverTruth.static(
        ecef, len(grid), cfg.receiver.clock_drift, cfg.receiver.clock_bias_s, grid.offsets_s()
    )
    rx = ReceiverTruth(rx.pos_m, rx.vel_mps, rx.clock_bias_s, rx.clock_drift, dict(cfg.receiver.lo_offsets))
    return grid, groups, site, rx
