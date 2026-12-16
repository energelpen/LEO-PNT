"""Static Doppler fix from front-end observations: association -> hypotheses -> batch LS.

This is the Week 4 pipeline (brief Section 12): it takes the ``Observation`` list written by
``leo-pnt process`` (unassociated or already labelled), a TLE set and a coarse prior position.
It returns the solution, every hypothesis that was tried (the mirror ambiguity is reported, not
hidden), and per-satellite residuals.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.association.associate import Assignment, Track, approx_ecef, associate, relabel
from leo_pnt.core.frames import ecef_to_enu_matrix, ecef_to_geodetic
from leo_pnt.core.types import Observation
from leo_pnt.estimation.batch_ls import StaticOptions
from leo_pnt.estimation.init import (
    GridResult,
    Hypothesis,
    InitResult,
    batch_with_states,
    grid_search,
    resolve,
    tca_hypotheses,
)
from leo_pnt.estimation.models import predict
from leo_pnt.orbits.tle import TleRecord
from leo_pnt.sim.measurement_sim import ObservationBatch

F64 = NDArray[np.float64]


@dataclass
class FixReport:
    assignments: list[Assignment]
    hypotheses: list[Hypothesis]
    grid: GridResult | None
    init: InitResult
    batch: ObservationBatch
    residual_hz: F64  # z - h at the solution, per row
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def pos_ecef(self) -> F64:
        return self.init.best.pos_ecef

    def lat_lon_h(self) -> tuple[float, float, float]:
        lat, lon, h = ecef_to_geodetic(self.pos_ecef)
        return math.degrees(float(lat)), math.degrees(float(lon)), float(h)

    def enu_sigma_m(self) -> F64:
        out: F64 = np.sqrt(np.diag(self.init.best.enu_cov()))
        return out

    def error_enu_m(self, truth_ecef: F64) -> F64:
        lat, lon, _ = ecef_to_geodetic(truth_ecef)
        out: F64 = ecef_to_enu_matrix(float(lat), float(lon)) @ (self.pos_ecef - truth_ecef)
        return out

    def solution_errors(self, truth_ecef: F64) -> list[dict[str, Any]]:
        """Horizontal error of every distinct solution (to show the mirror)."""
        lat, lon, _ = ecef_to_geodetic(truth_ecef)
        rot = ecef_to_enu_matrix(float(lat), float(lon))
        out = []
        for h, r in self.init.solutions:
            e = rot @ (r.pos_ecef - truth_ecef)
            out.append(
                {
                    "from": h.source,
                    "chi2": r.chi2,
                    "dof": r.dof,
                    "horizontal_error_m": float(np.hypot(e[0], e[1])),
                    "enu_m": e.tolist(),
                }
            )
        return out


def static_fix(
    obs: Sequence[Observation],
    records: Sequence[TleRecord],
    prior_lat_deg: float,
    prior_lon_deg: float,
    prior_h_m: float = 0.0,
    *,
    opts: StaticOptions | None = None,
    grid_half_width_deg: float = 8.0,
    grid_step_deg: float = 0.25,
    use_grid: bool = True,
    use_tca: bool = True,
    gate_hz: float = 50.0,
    sats: Sequence[str] | None = None,
    delta_chi2: float = 25.0,
) -> FixReport:
    o = opts or StaticOptions(estimate_sat_freq=True, sat_freq_prior_sigma=1e-5)
    prior = approx_ecef(prior_lat_deg, prior_lon_deg, prior_h_m)
    assignments: list[Assignment] = []
    if any(x.sat_id.startswith("UNASSOCIATED:") for x in obs):
        tracks = Track.from_observations([x for x in obs if x.sat_id.startswith("UNASSOCIATED:")])
        assignments = associate(tracks, records, prior, gate_hz)
        labelled = [x for x in obs if not x.sat_id.startswith("UNASSOCIATED:")] + relabel(obs, assignments)
    else:
        labelled = list(obs)
    if sats is not None:
        labelled = [x for x in labelled if x.sat_id in set(sats)]
    if not labelled:
        raise ValueError("no associated observations")
    batch, sp, sv = batch_with_states(labelled, records)
    hyps: list[Hypothesis] = []
    grid = None
    if use_grid:
        grid = grid_search(
            batch, sp, sv, prior_lat_deg, prior_lon_deg, grid_half_width_deg, grid_step_deg, prior_h_m
        )
        hyps += grid.minima
    if use_tca:
        by = {r.name: r for r in records}
        for sid in batch.sat_ids:
            try:
                hyps += tca_hypotheses([x for x in labelled if x.sat_id == sid], by[sid], prior_h_m)
            except ValueError:
                continue  # TCA not inside this track
    if not hyps:
        hyps = [Hypothesis(prior, "prior")]
    init = resolve(hyps, batch, sp, sv, o, delta_chi2)
    h, _ = predict(init.best.layout, init.best.x, batch, sp, sv)
    return FixReport(
        assignments,
        hyps,
        grid,
        init,
        batch,
        batch.value - h,
        {"n_obs": len(batch), "sats": list(batch.sat_ids)},
    )
