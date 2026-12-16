from __future__ import annotations

import numpy as np
import pytest

from leo_pnt.core.frames import ecef_to_enu_matrix, geodetic_to_ecef
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import GeodeticPosition, ObsKind
from leo_pnt.estimation.batch_ls import StaticOptions, fisher_information, solve_static
from leo_pnt.estimation.models import gather, static_layout
from leo_pnt.estimation.observability import crlb, mean_chi2_test
from leo_pnt.orbits.provider import TleEphemerisSet
from leo_pnt.orbits.tle import TleRecord
from leo_pnt.sim.measurement_sim import ReceiverTruth, SignalGroup, add_noise, build_geometry
from leo_pnt.sim.runner import truth_state


@pytest.fixture(scope="module")
def geom(orbcomm_tles: list[TleRecord], t_start: TimeTag, greenwich: GeodeticPosition):  # type: ignore[no-untyped-def]
    grid = UtcGrid.build(t_start, 4 * 3600.0, 2.0)
    g = SignalGroup(
        "orbcomm",
        TleEphemerisSet.from_records(orbcomm_tles),
        137.5e6,
        (ObsKind.DOPPLER,),
        {ObsKind.DOPPLER: 0.5},
    )
    site = geodetic_to_ecef(greenwich.lat_rad, greenwich.lon_rad, greenwich.height_m)
    rx = ReceiverTruth.static(site, len(grid), drift=3e-7, t_s=grid.offsets_s())
    return build_geometry([g], grid, rx)


def test_noise_free_recovers_truth(geom, greenwich: GeodeticPosition) -> None:  # type: ignore[no-untyped-def]
    b = geom.batch
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = static_layout(b)
    x_true = truth_state(lay, geom)
    rot = ecef_to_enu_matrix(greenwich.lat_rad, greenwich.lon_rad)
    x0 = x_true[lay["pos"]] + rot.T @ np.array([15e3, -12e3, 0.0])
    res = solve_static(b, sp, sv, x0, layout=lay)
    assert res.success
    assert np.linalg.norm(res.pos_ecef - x_true[lay["pos"]]) < 0.01
    assert res.x[lay["drift:rf0"]][0] == pytest.approx(x_true[lay["drift:rf0"]][0], abs=1e-5)


def test_monte_carlo_consistent_with_crlb(geom, greenwich: GeodeticPosition) -> None:  # type: ignore[no-untyped-def]
    b = geom.batch
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = static_layout(b)
    x_true = truth_state(lay, geom)
    p_crlb = crlb(fisher_information(b, sp, sv, x_true, lay))[lay["pos"], lay["pos"]]
    rng = np.random.default_rng(3)
    nees = []
    for _ in range(40):
        res = solve_static(
            add_noise(geom, rng), sp, sv, x_true[lay["pos"]] + rng.normal(size=3) * 3e3, layout=lay
        )
        e = res.pos_ecef - x_true[lay["pos"]]
        nees.append(float(e @ np.linalg.solve(p_crlb, e)))
    test = mean_chi2_test(np.array(nees), 3, confidence=0.99)
    assert test.passed, test


def test_height_constraint_tightens_vertical(geom, greenwich: GeodeticPosition) -> None:  # type: ignore[no-untyped-def]
    b = geom.batch
    sp, sv = gather(geom.sat_pos, b), gather(geom.sat_vel, b)
    lay = static_layout(b)
    x_true = truth_state(lay, geom)
    rot = ecef_to_enu_matrix(greenwich.lat_rad, greenwich.lon_rad)
    free = crlb(fisher_information(b, sp, sv, x_true, lay))
    con = crlb(
        fisher_information(
            b, sp, sv, x_true, lay, StaticOptions(height_constraint_m=greenwich.height_m, height_sigma_m=1.0)
        )
    )
    up_free = (rot @ free[:3, :3] @ rot.T)[2, 2]
    up_con = (rot @ con[:3, :3] @ rot.T)[2, 2]
    assert up_con < up_free and np.sqrt(up_con) < 1.0
