"""Week 4: observation I/O, association, TCA/grid initialisation, mirror handling, static fix."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from leo_pnt.association.associate import Track, approx_ecef, associate, predicted_doppler, relabel
from leo_pnt.core.frames import ecef_to_enu_matrix, geodetic_to_ecef
from leo_pnt.core.obs_io import read_observations_csv, write_observations_csv
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import GeodeticPosition, Observation, ObsKind
from leo_pnt.estimation.batch_ls import StaticOptions
from leo_pnt.estimation.fix import static_fix
from leo_pnt.estimation.init import Hypothesis, batch_with_states, resolve, tca_from_rate, tca_hypotheses
from leo_pnt.orbits.tle import TleRecord

F_REF = 137.5e6
START = TimeTag.from_iso("2026-12-16T07:02:59Z")


def _sim_obs(
    records: list[TleRecord],
    names: list[str],
    site: GeodeticPosition,
    dur: float = 900.0,
    sigma: float = 0.05,
    seed: int = 0,
    label_unassociated: bool = True,
) -> list[Observation]:
    """DOPPLER + DOPPLER_RATE at 1 Hz while above 5 deg, with a per-satellite offset and drift."""
    rng = np.random.default_rng(seed)
    r_rx = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    times = [START.add_seconds(float(t)) for t in np.arange(0.0, dur, 1.0)]
    by = {r.name: r for r in records}
    out: list[Observation] = []
    for k, name in enumerate(names):
        dop, el = predicted_doppler([by[name]], times, r_rx, F_REF)
        d, e = dop[0], el[0]
        rate = np.gradient(d, 1.0)
        off = rng.uniform(-400, 400)
        tid = f"UNASSOCIATED:{137400 + 25 * k}" if label_unassociated else name
        for i, t in enumerate(times):
            if e[i] < 5.0:
                continue
            common = dict(
                t_rx=t,
                sat_id=tid,
                constellation="orbcomm",
                carrier_hz=F_REF,
                frontend_id="fe0",
                cn0_dbhz=40.0,
            )
            out.append(
                Observation(
                    kind=ObsKind.DOPPLER, value=d[i] + off + rng.normal(0, sigma), sigma=sigma, **common
                )
            )  # type: ignore[arg-type]
            out.append(
                Observation(
                    kind=ObsKind.DOPPLER_RATE, value=rate[i] + rng.normal(0, 0.01), sigma=0.01, **common
                )
            )  # type: ignore[arg-type]
    return out


def _visible(records: list[TleRecord], site: GeodeticPosition, n: int) -> list[str]:
    r_rx = geodetic_to_ecef(site.lat_rad, site.lon_rad, site.height_m)
    times = [START.add_seconds(float(t)) for t in np.arange(0.0, 900.0, 10.0)]
    _, el = predicted_doppler(records, times, r_rx, F_REF)
    score = np.sum(el > 5.0, axis=1)
    order = np.argsort(score)[::-1]
    return [records[i].name for i in order[:n] if score[i] > 15]


def test_obs_csv_roundtrip(
    tmp_path: Path, orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition
) -> None:
    obs = _sim_obs(orbcomm_tles, _visible(orbcomm_tles, greenwich, 1), greenwich, dur=200.0)
    obs = [Observation(**{**o.__dict__, "meta": {"a": 1}}) for o in obs[:20]]
    write_observations_csv(obs, tmp_path / "o.csv")
    back = read_observations_csv(tmp_path / "o.csv")
    assert len(back) == 20
    for a, b in zip(obs, back, strict=True):
        assert (
            a.t_rx.seconds_since(b.t_rx) == 0.0
            and a.value == b.value
            and a.kind is b.kind
            and b.meta == {"a": 1}
        )


def test_association_hungarian_with_offsets(
    orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition
) -> None:
    names = _visible(orbcomm_tles, greenwich, 3)
    assert len(names) >= 2
    obs = _sim_obs(orbcomm_tles, names, greenwich)
    prior = approx_ecef(51.8, 0.4, 0.0)  # ~40 km from truth
    asg = associate(Track.from_observations(obs), orbcomm_tles, prior)
    got = {a.track_id: a.sat_id for a in asg}
    want = {f"UNASSOCIATED:{137400 + 25 * k}": n for k, n in enumerate(names)}
    assert got == want
    assert all(a.margin > 3 for a in asg)
    lab = relabel(obs, asg)
    assert {o.sat_id for o in lab} == set(names) and "track_id" in lab[0].meta


def test_association_gates_unknown_satellite(
    orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition
) -> None:
    names = _visible(orbcomm_tles, greenwich, 2)
    obs = _sim_obs(orbcomm_tles, names, greenwich)
    others = [r for r in orbcomm_tles if r.name != names[0]]  # the first satellite has no TLE
    asg = associate(Track.from_observations(obs), others, approx_ecef(51.5, 0.0, 0.0))
    by = {a.track_id: a for a in asg}
    assert by["UNASSOCIATED:137400"].sat_id is None
    assert by["UNASSOCIATED:137425"].sat_id == names[1]


def test_tca_from_rate_parabola() -> None:
    t = np.arange(0.0, 100.0)
    rate = -20 + 0.01 * (t - 47.3) ** 2
    tca, r = tca_from_rate(t, rate)
    assert tca == pytest.approx(47.3, abs=1e-6) and r == pytest.approx(-20.0, abs=1e-6)


def test_tca_gives_both_mirror_hypotheses(orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition) -> None:
    name = _visible(orbcomm_tles, greenwich, 1)[0]
    obs = _sim_obs(orbcomm_tles, [name], greenwich, label_unassociated=False)
    rec = next(r for r in orbcomm_tles if r.name == name)
    hyps = tca_hypotheses(obs, rec, greenwich.height_m)
    assert {h.source.rsplit(":", 1)[1] for h in hyps} == {"left", "right"}
    truth = geodetic_to_ecef(greenwich.lat_rad, greenwich.lon_rad, greenwich.height_m)
    d = sorted(float(np.linalg.norm(h.pos_ecef - truth)) for h in hyps)
    assert d[0] < 300e3 < d[1]  # one near the truth, the mirror far on the other side


def test_static_fix_multi_satellite(orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition) -> None:
    names = _visible(orbcomm_tles, greenwich, 3)
    obs = _sim_obs(orbcomm_tles, names, greenwich, sigma=0.05)
    rep = static_fix(obs, orbcomm_tles, 51.8, 0.4, greenwich.height_m, grid_half_width_deg=3.0)
    truth = geodetic_to_ecef(greenwich.lat_rad, greenwich.lon_rad, greenwich.height_m)
    e = rep.error_enu_m(truth)
    sig = rep.enu_sigma_m()
    assert np.hypot(e[0], e[1]) < 50.0
    assert np.all(np.abs(e) < 5 * sig + 1.0)
    assert rep.init.resolved
    assert rep.init.best.chi2 / rep.init.best.dof == pytest.approx(1.0, abs=0.3)


def test_mirror_kept_when_data_cannot_resolve(
    orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition
) -> None:
    """Very noisy single pass: the mirror solutions are statistically equivalent -> unresolved."""
    name = _visible(orbcomm_tles, greenwich, 1)[0]
    obs = _sim_obs(orbcomm_tles, [name], greenwich, sigma=200.0, label_unassociated=False)
    rec = next(r for r in orbcomm_tles if r.name == name)
    obs_rate_clean = _sim_obs(orbcomm_tles, [name], greenwich, sigma=0.05, label_unassociated=False)
    hyps = tca_hypotheses(obs_rate_clean, rec, greenwich.height_m)
    dop_only = [o for o in obs if o.kind is ObsKind.DOPPLER]
    batch, sp, sv = batch_with_states(dop_only, orbcomm_tles)
    opts = StaticOptions(
        estimate_sat_freq=True,
        sat_freq_prior_sigma=1e-5,
        height_constraint_m=greenwich.height_m,
        height_sigma_m=5.0,
    )
    res = resolve(hyps, batch, sp, sv, opts)
    assert len(res.solutions) == 2
    assert not res.resolved and res.delta_chi2 < 25.0


def test_resolve_merges_identical_solutions(
    orbcomm_tles: list[TleRecord], greenwich: GeodeticPosition
) -> None:
    names = _visible(orbcomm_tles, greenwich, 2)
    obs = _sim_obs(orbcomm_tles, names, greenwich, label_unassociated=False)
    batch, sp, sv = batch_with_states([o for o in obs if o.kind is ObsKind.DOPPLER], orbcomm_tles)
    truth = geodetic_to_ecef(greenwich.lat_rad, greenwich.lon_rad, greenwich.height_m)
    rot = ecef_to_enu_matrix(greenwich.lat_rad, greenwich.lon_rad)
    hyps = [Hypothesis(truth + rot.T @ np.array([d, -d, 0.0]), f"h{d}") for d in (5e3, 2e4)]
    res = resolve(hyps, batch, sp, sv, StaticOptions(estimate_sat_freq=True, sat_freq_prior_sigma=1e-5))
    assert len(res.solutions) == 1 and res.resolved and math.isinf(res.delta_chi2)
