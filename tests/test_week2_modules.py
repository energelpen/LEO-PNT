from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from leo_pnt.core.constants import MU_E, WGS84_A
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import Frame
from leo_pnt.orbits.ephemeris_io import (
    from_ephemeris_set,
    read_csv,
    read_mat,
    read_oem,
    write_csv,
    write_mat,
    write_oem,
)
from leo_pnt.orbits.interpolate import lagrange
from leo_pnt.orbits.provider import TleEphemerisSet
from leo_pnt.orbits.tle import TleRecord, load_tle_file
from leo_pnt.orbits.walker import WalkerConstellation, WalkerShell, j2_rates, shell_elements
from leo_pnt.sensors.gnss import BroadcastEphemerisSet, gps_seconds, rawx_to_observations, read_rinex3_nav
from leo_pnt.sim.clocks import TCXO, simulate_clock
from tests.conftest import ROOT

NAV = ROOT / "tests" / "fixtures" / "brdc_gps_2026-12-15T12.rnx"
GPS_TLE = ROOT / "tests" / "fixtures" / "gps-ops_2026-12-16.tle"


# ---- Walker -----------------------------------------------------------------------------


def test_walker_geometry() -> None:
    sh = WalkerShell(55.0, 168, 12, 1, 1200e3)
    els = shell_elements(sh)
    assert len(els) == 168
    raans = sorted({round(math.degrees(e.raan_rad), 6) for e in els})
    assert len(raans) == 12 and raans[1] - raans[0] == pytest.approx(30.0)
    star = shell_elements(WalkerShell(87.0, 48, 6, 1, 1200e3, pattern="star"))
    assert max(math.degrees(e.raan_rad) for e in star) == pytest.approx(150.0)
    with pytest.raises(ValueError):
        WalkerShell(55.0, 100, 12, 1, 1200e3)


def test_walker_orbit_radius_period_and_j2_drift() -> None:
    epoch = TimeTag.from_iso("2026-12-16T00:00:00Z")
    c = WalkerConstellation.from_shells([WalkerShell(55.0, 24, 3, 1, 1200e3)], epoch)
    a = WGS84_A + 1200e3
    t = np.linspace(0, 86400, 2001)
    r, v = c.eci(t)
    np.testing.assert_allclose(np.linalg.norm(r, axis=-1), a, rtol=1e-12)
    # velocity equals the time derivative of position
    fd = (c.eci(t + 0.5)[0] - c.eci(t - 0.5)[0]) / 1.0
    assert np.max(np.linalg.norm(fd - v, axis=-1)) < 1e-3
    # RAAN drift equals the J2 secular rate
    h = np.cross(r[0], v[0])
    raan = np.unwrap(np.arctan2(h[:, 0], -h[:, 1]))
    rate = np.polyfit(t, raan, 1)[0]
    assert rate == pytest.approx(j2_rates(a, math.radians(55.0))[0], rel=1e-3)
    n = math.sqrt(MU_E / a**3)
    expected = -1.5 * n * 1.08262668355e-3 * (WGS84_A / a) ** 2 * math.cos(math.radians(55.0))
    assert math.degrees(rate) * 86400 == pytest.approx(math.degrees(expected) * 86400, abs=0.01)
    assert 2 * math.pi / n / 60 == pytest.approx(109.4, abs=0.2)  # period in minutes


def test_walker_itrs_shape() -> None:
    epoch = TimeTag.from_iso("2026-12-16T00:00:00Z")
    c = WalkerConstellation.from_shells(
        [WalkerShell(55.0, 12, 3, 1, 1200e3), WalkerShell(87.0, 8, 2, 1, 1200e3, raan_offset_deg=15)], epoch
    )
    p, _v = c.itrs(UtcGrid.build(epoch, 600.0, 60.0))
    assert p.shape == (20, 11, 3) and len(c.sat_ids) == 20


# ---- interpolation and ephemeris I/O ------------------------------------------------------


def test_lagrange_reproduces_polynomial() -> None:
    t = np.arange(0.0, 20.0)
    y = 3 * t**5 - t**2 + 1
    q = np.array([0.3, 7.7, 18.9])
    np.testing.assert_allclose(lagrange(t, y, q, order=6), 3 * q**5 - q**2 + 1, rtol=1e-10)
    with pytest.raises(ValueError):
        lagrange(t, y, [25.0])


def test_ephemeris_io_round_trips(tmp_path: Path, orbcomm_tles: list[TleRecord], t_start: TimeTag) -> None:
    eph = TleEphemerisSet.from_records(orbcomm_tles[:1])
    tab = from_ephemeris_set(eph, 0, UtcGrid.build(t_start, 3600.0, 60.0))
    write_oem(tmp_path / "a.oem", [tab])
    write_csv(tmp_path / "a.csv", tab)
    write_mat(tmp_path / "a.mat", tab)
    for back in (read_oem(tmp_path / "a.oem")[0], read_csv(tmp_path / "a.csv"), read_mat(tmp_path / "a.mat")):
        assert back.frame is Frame.ITRS
        assert back.start.seconds_since(tab.start) == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(back.pos_m, tab.pos_m, atol=1e-5)
        np.testing.assert_allclose(back.vel_mps, tab.vel_mps, atol=1e-8)


def test_tabulated_interpolation_accuracy(orbcomm_tles: list[TleRecord], t_start: TimeTag) -> None:
    eph = TleEphemerisSet.from_records(orbcomm_tles[:1])
    tab = from_ephemeris_set(eph, 0, UtcGrid.build(t_start, 3600.0, 60.0))
    fine = UtcGrid.build(t_start.add_seconds(300.0), 3000.0, 7.0)
    p_ref, _ = eph.itrs(fine)
    p_int, _ = tab.itrs(fine)
    assert np.max(np.linalg.norm(p_int - p_ref, axis=-1)) < 0.01  # metres


# ---- GNSS --------------------------------------------------------------------------------


def test_rinex_nav_parse_and_orbit() -> None:
    recs = read_rinex3_nav(NAV)
    assert len(recs) == 29 and all(r.sv.startswith("G") for r in recs)
    g24 = next(r for r in recs if r.sv == "G24")
    assert g24.sqrt_a == pytest.approx(5153.723049164)
    assert g24.toe_sow == 216000.0 and g24.week == 2449
    eph = BroadcastEphemerisSet.from_records(recs)
    p, _v = eph.itrs(UtcGrid.build(TimeTag.from_iso("2026-12-15T12:00:00Z"), 3600.0, 300.0))
    rad = np.linalg.norm(p, axis=-1)
    assert np.all((rad > 2.5e7) & (rad < 2.75e7))
    clk = eph.clock_bias_s(UtcGrid.build(TimeTag.from_iso("2026-12-15T12:00:00Z"), 60.0, 60.0))
    assert np.all(np.abs(clk) < 1e-3)


def test_broadcast_vs_tle_gps() -> None:
    """GPS broadcast ephemeris and GPS TLEs agree to TLE accuracy (km level)."""
    eph = BroadcastEphemerisSet.from_records(read_rinex3_nav(NAV))
    tles = {int(m.group(1)): t for t in load_tle_file(GPS_TLE) if (m := re.search(r"PRN (\d+)", t.name))}
    grid = UtcGrid.build(TimeTag.from_iso("2026-12-15T12:00:00Z"), 3600.0, 600.0)
    p, _ = eph.itrs(grid)
    worst = 0.0
    for i, sv in enumerate(eph.sat_ids):
        pt, _ = TleEphemerisSet((tles[int(sv[1:])],)).itrs(grid)
        worst = max(worst, float(np.max(np.linalg.norm(pt[0] - p[i], axis=-1))))
    assert worst < 10e3


def test_ubx_rawx_to_observations() -> None:
    from pyubx2 import GET, UBXMessage, UBXReader

    msg = UBXMessage(
        "RXM",
        "RXM-RAWX",
        GET,
        rcvTow=216000.5,
        week=2449,
        leapS=18,
        numMeas=2,
        prMes_01=2.1e7,
        cpMes_01=1.1e8,
        doMes_01=-1234.5,
        gnssId_01=0,
        svId_01=5,
        sigId_01=0,
        freqId_01=0,
        locktime_01=1000,
        cno_01=40,
        prStd_01=3,
        cpStd_01=2,
        doStd_01=4,
        prValid_01=1,
        cpValid_01=1,
        prMes_02=2.2e7,
        cpMes_02=0.0,
        doMes_02=800.0,
        gnssId_02=2,
        svId_02=11,
        sigId_02=0,
        freqId_02=0,
        locktime_02=10,
        cno_02=35,
        prStd_02=5,
        cpStd_02=0,
        doStd_02=5,
        prValid_02=1,
        cpValid_02=0,
    )
    parsed = UBXReader.parse(msg.serialize())
    obs = rawx_to_observations(parsed)
    kinds = [(o.sat_id, o.kind.value) for o in obs]
    assert ("G05", "PSEUDORANGE") in kinds and ("G05", "CARRIER_PHASE") in kinds
    assert ("E11", "DOPPLER") in kinds and ("E11", "CARRIER_PHASE") not in kinds
    pr = next(o for o in obs if o.sat_id == "G05" and o.kind.value == "PSEUDORANGE")
    assert pr.value == pytest.approx(2.1e7) and pr.sigma == pytest.approx(0.08)
    assert gps_seconds(pr.t_rx) == pytest.approx(2449 * 604800 + 216000.5)


# ---- clocks ------------------------------------------------------------------------------


def test_clock_model() -> None:
    q = TCXO.q_matrix(1.0)
    assert np.all(np.linalg.eigvalsh(q) > 0)
    x = simulate_clock(TCXO, np.arange(0.0, 100.0), np.random.default_rng(0))
    assert x.shape == (100, 2)
    assert abs(x[0, 1]) < 5 * TCXO.initial_offset_sigma
    assert TCXO.allan_deviation(1.0) == pytest.approx(math.sqrt(1e-19 + 2 * math.pi**2 / 3 * 2e-20))
