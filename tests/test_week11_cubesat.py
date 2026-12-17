"""Week 11: ECEF orbit dynamics and the LEO-to-LEO CubeSat receiver."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from leo_pnt.core.constants import MU_E, WGS84_A
from leo_pnt.orbits.ecef_dynamics import circular_orbit_state, propagate, step_with_stm
from leo_pnt.sim.cubesat import CubeSatCfg, run_cubesat

ROOT = Path(__file__).resolve().parents[1]


def test_orbit_period_and_radius_hold() -> None:
    s0 = circular_orbit_state(500e3, 97.4)
    a = WGS84_A + 500e3
    period = 2 * np.pi * np.sqrt(a**3 / MU_E)
    s1 = propagate(s0, period)
    r0, r1 = np.linalg.norm(s0[:3]), np.linalg.norm(s1[:3])
    assert abs(r1 - r0) < 20e3  # J2 makes the orbit slightly non-circular, not tens of km
    # ECEF: the Earth turned under the orbit by OMEGA_E * period, so positions differ
    assert np.linalg.norm(s1[:3] - s0[:3]) > 100e3


def test_stm_matches_finite_perturbation() -> None:
    s0 = circular_orbit_state(500e3, 53.0, 20.0, 40.0)
    s1, phi = step_with_stm(s0, 10.0)
    d = np.array([5.0, -3.0, 2.0, 0.01, 0.02, -0.01])
    lin = s1 + phi @ d
    assert np.max(np.abs(propagate(s0 + d, 10.0) - lin)[:3]) < 1e-3


def test_cubesat_gps_short_run() -> None:
    raw = yaml.safe_load((ROOT / "configs/cubesat/cubesat_gps.yaml").read_text(encoding="utf-8"))
    cfg = CubeSatCfg.model_validate(raw).model_copy(update={"duration_s": 2000.0})
    m = run_cubesat(cfg, ROOT, runs=1)
    assert m["mean_visible_satellites"]["GPS"] > 6
    assert m["pos_err_3d_after_30min_m"]["max"] < 30.0


def test_tuned_configs_load_and_inflate() -> None:
    import yaml

    from leo_pnt.sim.cubesat import CubeSatCfg

    for n in ("cubesat_gps_tuned", "cubesat_gps_ded216_tuned"):
        d = yaml.safe_load(Path(f"configs/cubesat/{n}.yaml").read_text(encoding="utf-8"))
        c = CubeSatCfg(**d)
        assert c.name == n and c.filter_pr_gm_inflation > 0
