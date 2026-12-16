"""Week 9: coverage/DOP metrics, Pareto filter, link geometry and the Orekit cross-check."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from leo_pnt.analysis.tradeoff import Grid, coverage, epoch_metrics, pareto_front, slant_range_m
from leo_pnt.core.constants import WGS84_A
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import load_tle_file
from leo_pnt.orbits.walker import WalkerConstellation, WalkerShell

ROOT = Path(__file__).resolve().parents[1]


def test_grid_weights_and_latitude_limit() -> None:
    g = Grid.build(10.0)
    assert g.ecef_m.shape == (18 * 36, 3)
    assert math.isclose(float(g.weight.sum()), 1.0)
    # equatorial cells weigh more than polar ones (area weighting)
    assert g.weight[np.argmin(np.abs(g.lat_rad))] > g.weight[np.argmax(g.lat_rad)]
    assert np.all(np.abs(np.degrees(Grid.build(10.0, 70.0).lat_rad)) <= 70.0)


def test_slant_range_limits() -> None:
    assert math.isclose(slant_range_m(1200e3, 90.0), 1200e3, rel_tol=1e-9)
    # horizon range sqrt((R+h)^2 - R^2)
    r = WGS84_A + 1200e3
    assert math.isclose(slant_range_m(1200e3, 0.0), math.sqrt(r * r - WGS84_A**2), rel_tol=1e-9)


def test_pareto_front() -> None:
    pts = np.array([[1.0, 5.0], [2.0, 2.0], [3.0, 3.0], [5.0, 1.0], [2.0, 2.0]])
    front = pareto_front(pts)
    assert front.tolist() == [True, True, False, True, True]


def test_dops_symmetric_geometry() -> None:
    """Four satellites (zenith + three at 30 deg elevation, 120 deg apart): known PDOP."""
    g = Grid.build(90.0)  # 2 x 4 points; use the first one
    site, up = g.ecef_m[0], g.up[0]
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    dirs = [up]
    for az in (0.0, 120.0, 240.0):
        a, e = math.radians(az), math.radians(30.0)
        dirs.append(math.cos(e) * (math.sin(a) * east + math.cos(a) * north) + math.sin(e) * up)
    sat = np.array([site + 2e7 * d for d in dirs])
    vel = np.zeros_like(sat)
    vel[:, 2] = 3e3
    n_vis, pdop, _ = epoch_metrics(
        sat, vel, Grid(g.lat_rad[:1], g.lon_rad[:1], g.ecef_m[:1], g.up[:1], g.weight[:1]), 10.0
    )
    h = np.array([[*(-d), 1.0] for d in dirs])
    expect = math.sqrt(np.trace(np.linalg.inv(h.T @ h)[:3, :3]))
    assert n_vis[0] == 4
    assert math.isclose(float(pdop[0]), expect, rel_tol=1e-9)


def test_gps_coverage_is_sane() -> None:
    recs = load_tle_file(ROOT / "tests/fixtures/gps-ops_2026-12-16.tle")
    ug = UtcGrid.build(TimeTag.from_iso("2026-12-16T00:00:00Z"), 3600.0, 1800.0)
    p = propagate_itrs(recs, ug)
    c = coverage(p.pos_m, p.vel_mps, Grid.build(20.0), 10.0)
    assert 7.0 < c["mean_visible"] < 13.0
    assert c["p_ge4"] == 1.0
    assert 1.2 < c["pdop_median"] < 3.0


def test_polar_shell_fills_polar_gap() -> None:
    t0 = TimeTag.from_iso("2026-12-16T00:00:00Z")
    ug = UtcGrid.build(t0, 3600.0, 900.0)
    g = Grid.build(15.0)
    incl = WalkerConstellation.from_shells([WalkerShell(55.0, 168, 12, 1, 1200e3)], t0)
    hyb = WalkerConstellation.from_shells(
        [WalkerShell(55.0, 168, 12, 1, 1200e3), WalkerShell(87.0, 48, 6, 1, 1200e3, raan_offset_deg=15.0)], t0
    )
    a = coverage(*incl.itrs(ug), g, 10.0)
    b = coverage(*hyb.itrs(ug), g, 10.0)
    assert a["min_visible"] == 0  # the 55 deg shell leaves the poles uncovered
    assert b["min_visible"] >= 3
    assert b["p_ge4"] > a["p_ge4"]


@pytest.mark.skipif(
    importlib.util.find_spec("orekit_jpype") is None or not (ROOT / "data/orekit/orekit-data.zip").exists(),
    reason="Orekit (pip install -e .[orekit]) and data/orekit/orekit-data.zip needed",
)
def test_walker_close_to_orekit_over_one_day() -> None:
    import faulthandler

    from leo_pnt.orbits import orekit_prop

    # the JVM uses access violations internally on Windows; pytest's fault handler would print
    # them as crashes
    faulthandler.disable()
    orekit_prop.start(ROOT / "data/orekit/orekit-data.zip")
    r = orekit_prop.walker_vs_orekit(
        WalkerShell(55.0, 168, 12, 1, 1200e3), TimeTag.from_iso("2026-12-16T00:00:00Z"), 1.0, 3600.0, n_sats=1
    )
    s = r["sats"][0]
    # mean-element model vs osculating numerical orbit: tens of km, never hundreds
    assert s["max_total_m"] < 50e3
    assert abs(s["intrack_drift_m_per_day"]) < 10e3
