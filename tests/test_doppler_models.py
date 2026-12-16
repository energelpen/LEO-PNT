from __future__ import annotations

import numpy as np
import pytest

from leo_pnt.channel.doppler import doppler_hz, range_rate, range_rate_jacobians
from leo_pnt.core.constants import OMEGA_E, C
from leo_pnt.core.frames import geodetic_to_ecef, teme_to_itrs
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import ObsKind
from leo_pnt.estimation.models import StateLayout, numeric_jacobian, predict
from leo_pnt.orbits.sgp4_prop import propagate_itrs
from leo_pnt.orbits.tle import TleRecord
from leo_pnt.sim.measurement_sim import KIND_INDEX, ObservationBatch

RNG = np.random.default_rng(7)
SITE = geodetic_to_ecef(np.radians(51.48), 0.0, 46.0)


def _random_geometry(n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    up = SITE / np.linalg.norm(SITE)
    r_s = SITE + 1.5e6 * (up + 0.6 * RNG.normal(size=(n, 3)))
    v_s = RNG.normal(size=(n, 3)) * 5e3
    return r_s, v_s


def test_sign_convention_approach_positive() -> None:
    r_s = SITE + np.array([1.0e6, 0.0, 0.0])
    v_toward = np.array([-7e3, 0.0, 0.0])
    a = range_rate(r_s, v_toward, SITE, light_time=False)
    r = range_rate(r_s, -v_toward, SITE, light_time=False)
    assert float(doppler_hz(a.rho_dot_mps, 137.5e6)) > 0  # approaching -> positive Doppler
    assert float(doppler_hz(r.rho_dot_mps, 137.5e6)) < 0  # receding -> negative Doppler


def test_jacobians_vs_finite_differences_instantaneous() -> None:
    r_s, v_s = _random_geometry()
    r_r = np.tile(SITE, (len(r_s), 1))
    v_r = RNG.normal(size=r_r.shape) * 20.0
    base = range_rate(r_s, v_s, r_r, v_r, light_time=False)
    jac = range_rate_jacobians(base)
    args = [r_r, v_r, r_s, v_s]
    for which in range(4):
        for k in range(3):
            step = 1.0 if which in (0, 2) else 0.01
            ap, am = [a.copy() for a in args], [a.copy() for a in args]
            ap[which][:, k] += step
            am[which][:, k] -= step
            fp = range_rate(ap[2], ap[3], ap[0], ap[1], light_time=False).rho_dot_mps
            fm = range_rate(am[2], am[3], am[0], am[1], light_time=False).rho_dot_mps
            fd = (fp - fm) / (2 * step)
            np.testing.assert_allclose(jac[which][:, k], fd, rtol=1e-5, atol=1e-9)


def _batch(n: int, kinds: list[ObsKind]) -> ObservationBatch:
    m = n * len(kinds)
    return ObservationBatch(
        TimeTag.from_iso("2026-12-16T00:00:00Z"),
        np.zeros(m),
        np.zeros(m, dtype=np.int64),
        np.zeros(1),
        np.tile(np.arange(n), len(kinds)).astype(np.int64),
        np.repeat([KIND_INDEX[k] for k in kinds], n).astype(np.int64),
        np.zeros(m),
        np.ones(m),
        np.full(m, 1.6e9),
        np.zeros(m, dtype=np.int64),
        tuple(f"S{i}" for i in range(n)),
        ("c",) * n,
        ("rf0",),
    )


@pytest.mark.parametrize(
    "kind", [ObsKind.DOPPLER, ObsKind.DOPPLER_RATE, ObsKind.PSEUDORANGE, ObsKind.PSEUDORANGE_RATE]
)
def test_model_jacobian_vs_numeric(kind: ObsKind) -> None:
    r_s, v_s = _random_geometry(12)
    b = _batch(12, [kind])
    lay = StateLayout()
    lay.add("pos", 3)
    lay.add("drift:rf0", 1)
    if kind is ObsKind.PSEUDORANGE:
        lay.add("bias:rf0:c", 1)
    lay.add("df:S3", 1)
    x = np.concatenate([SITE + 100.0, [50.0], [3.0] * (lay.size - 4)])
    _, h_an = predict(lay, x, b, r_s, v_s)
    h_num = numeric_jacobian(lay, x, b, r_s, v_s, steps=[1.0] * lay.size)
    scale = np.max(np.abs(h_num), axis=0) + 1e-12
    np.testing.assert_allclose(h_an / scale, h_num / scale, atol=2e-4)


def test_light_time_range_rate_vs_exact_sgp4(orbcomm_tles: list[TleRecord], t_start: TimeTag) -> None:
    """Light-time/Sagnac model vs finite differences of the exact light-time range (SGP4 truth).

    SGP4's analytic velocity is only consistent with the derivative of its position to a few
    mm/s, so the absolute check uses 1 cm/s; the light-time *correction* itself is checked
    to 0.5 mm/s by differencing with/without light time.
    """
    from sgp4.api import SatrecArray

    rec = orbcomm_tles[6]
    grid = UtcGrid.build(t_start, 7200.0, 1.0)
    res = propagate_itrs([rec], grid)
    p, v = res.pos_m[0], res.vel_mps[0]
    k = int(np.argmin(np.linalg.norm(p - SITE, axis=1)))
    sats = SatrecArray([rec.satrec()])
    t_sky = grid.to_skyfield()

    def exact_rho(i: int, dt: float, light_time: bool = True) -> float:
        jd, fr = grid.jd[i], grid.fr[i] + dt / 86400.0
        tau = float(np.linalg.norm(p[i] - SITE) / C) if light_time else 0.0
        rot = p[i]
        for _ in range(6 if light_time else 1):
            _, r, vv = sats.sgp4(np.array([jd]), np.array([fr - tau / 86400.0]))
            ut1 = t_sky.ut1_fraction[i] + (dt - tau) / 86400.0
            re, _ = teme_to_itrs(r[0, 0] * 1e3, vv[0, 0] * 1e3, t_sky.whole[i], ut1)
            c, s = np.cos(OMEGA_E * tau), np.sin(OMEGA_E * tau)
            rot = np.array([c * re[0] + s * re[1], -s * re[0] + c * re[1], re[2]])
            if light_time:
                tau = float(np.linalg.norm(rot - SITE) / C)
        return float(np.linalg.norm(rot - SITE))

    h = 0.5
    for i in (k - 300, k, k + 300):
        fd = {lt: (exact_rho(i, h, lt) - exact_rho(i, -h, lt)) / (2 * h) for lt in (True, False)}
        fd_acc = (exact_rho(i, h) - 2 * exact_rho(i, 0.0) + exact_rho(i, -h)) / h**2
        rr = range_rate(p[i], v[i], SITE)
        rr0 = range_rate(p[i], v[i], SITE, light_time=False)
        assert abs(float(rr.rho_m) - exact_rho(i, 0.0)) < 1e-3
        assert abs(float(rr.rho_dot_mps) - fd[True]) < 1e-2
        lt_model = float(rr.rho_dot_mps - rr0.rho_dot_mps)
        assert abs(lt_model - (fd[True] - fd[False])) < 5e-4
        assert abs(float(rr.rho_ddot_mps2) - fd_acc) < 2e-2
