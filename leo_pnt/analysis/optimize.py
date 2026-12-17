"""NSGA-II search of the dedicated LEO-PNT constellation design space (brief Section 9.2, pymoo).

Extends the Week 9 grid search (``trade_study.py``), which fixed the inclined shell at 55° with
12 planes and phasing F = 1, to a multi-objective genetic search over:

- altitude 800-1300 km (50 km steps, both shells at the same altitude),
- inclined shell: inclination 45-65°, 8-16 planes, 6-16 satellites per plane, phasing F,
- near-polar shell (87°): 0, 4, 6 or 8 planes, 4-12 satellites per plane.

Objectives (all minimised): satellite count, 1 - P(>= 6 visible), PDOP 95th percentile (capped
at 30 where unavailable), minus the link margin at the 10° mask. Constraint: P(>= 4 visible)
>= 0.99. Evaluation uses the coarse screening grid of :class:`TradeConfig`; the resolution is
saved with the result. SIMULATED (two-body + J2 secular Walker propagation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.analysis.trade_study import EPOCH, TradeConfig
from leo_pnt.analysis.tradeoff import Grid, cn0_at_elevation, coverage, pareto_front
from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.orbits.walker import WalkerConstellation, WalkerShell

POLAR_PLANES = (0, 4, 6, 8)
# variable bounds: alt index, incl deg, planes A, sats/plane A, F index (fraction), polar idx, sats/plane B
XL = np.array([0, 45, 8, 6, 0, 0, 4])
XU = np.array([10, 65, 16, 16, 7, 3, 12])


@dataclass(frozen=True)
class Design:
    altitude_km: float
    incl_deg: float
    planes_a: int
    per_plane_a: int
    phasing_a: int
    planes_b: int
    per_plane_b: int

    @classmethod
    def decode(cls, x: NDArray[np.float64]) -> Design:
        v = np.rint(x).astype(int)
        planes_a = int(v[2])
        planes_b = POLAR_PLANES[int(v[5])]
        return cls(
            800.0 + 50.0 * int(v[0]),
            float(v[1]),
            planes_a,
            int(v[3]),
            int(v[4]) % planes_a,
            planes_b,
            int(v[6]) if planes_b else 0,
        )

    @property
    def n_sats(self) -> int:
        return self.planes_a * self.per_plane_a + self.planes_b * self.per_plane_b

    @property
    def label(self) -> str:
        a = f"{self.incl_deg:g}x{self.planes_a * self.per_plane_a}/{self.planes_a}/{self.phasing_a}"
        b = f"+87x{self.planes_b * self.per_plane_b}/{self.planes_b}" if self.planes_b else ""
        return f"{a}{b}@{self.altitude_km:g}km"

    def shells(self) -> list[WalkerShell]:
        out = [
            WalkerShell(
                self.incl_deg,
                self.planes_a * self.per_plane_a,
                self.planes_a,
                self.phasing_a,
                self.altitude_km * 1e3,
                name="A",
            )
        ]
        if self.planes_b:
            out.append(
                WalkerShell(
                    87.0,
                    self.planes_b * self.per_plane_b,
                    self.planes_b,
                    1,
                    self.altitude_km * 1e3,
                    raan_offset_deg=15.0,
                    phase_offset_deg=7.5,
                    name="B",
                )
            )
        return out


def evaluate(d: Design, grid: Grid, ug: UtcGrid, cfg: TradeConfig) -> dict[str, Any]:
    w = WalkerConstellation.from_shells(d.shells(), TimeTag.from_iso(EPOCH))
    pos, vel = w.itrs(ug)
    cov = coverage(pos, vel, grid, cfg.mask_deg)
    cn0 = cn0_at_elevation(
        d.altitude_km * 1e3,
        cfg.mask_deg,
        cfg.pnt_freq_hz,
        cfg.pnt_eirp_dbw,
        cfg.rx_gain_dbi,
        cfg.rx_t_sys_k,
        cfg.rx_loss_db,
    )
    return {
        "label": d.label,
        "design": d.__dict__,
        "n_sats": d.n_sats,
        "global": cov,
        "link_margin_db": cn0 - cfg.required_cn0_dbhz,
    }


def run_nsga2(
    cfg: TradeConfig, pop_size: int = 24, generations: int = 10, seed: int = 1, log: Any = print
) -> dict[str, Any]:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.optimize import minimize

    grid = Grid.build(cfg.screen_grid_deg)
    ug = UtcGrid.build(TimeTag.from_iso(EPOCH), cfg.screen_hours * 3600.0, cfg.screen_step_s)
    cache: dict[str, dict[str, Any]] = {}

    def score(x: NDArray[np.float64]) -> dict[str, Any]:
        d = Design.decode(x)
        if d.label not in cache:
            cache[d.label] = evaluate(d, grid, ug, cfg)
            g = cache[d.label]["global"]
            log(
                f"eval {len(cache):4d} {d.label}: N={d.n_sats} >=4 {g['p_ge4']:.4f} "
                f">=6 {g['p_ge6']:.4f} PDOP95 {g['pdop_p95']:.2f}"
            )
        return cache[d.label]

    class Problem(ElementwiseProblem):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(n_var=7, n_obj=4, n_ieq_constr=1, xl=XL, xu=XU, vtype=int)

        def _evaluate(self, x: NDArray[np.float64], out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            m = score(x)
            g = m["global"]
            out["F"] = [m["n_sats"], 1.0 - g["p_ge6"], min(g["pdop_p95"], 30.0), -m["link_margin_db"]]
            out["G"] = [0.99 - g["p_ge4"]]

    algo = NSGA2(
        pop_size=pop_size,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
    res = minimize(Problem(), algo, ("n_gen", generations), seed=seed, verbose=False)
    evaluated = list(cache.values())
    feas = [m for m in evaluated if m["global"]["p_ge4"] >= 0.99]
    obj = np.array(
        [
            [m["n_sats"], 1 - m["global"]["p_ge6"], min(m["global"]["pdop_p95"], 30.0), -m["link_margin_db"]]
            for m in feas
        ]
    )
    front = pareto_front(obj) if len(feas) else np.zeros(0, dtype=bool)
    for m, f in zip(feas, front, strict=True):
        m["pareto"] = bool(f)
    final = (
        [Design.decode(np.asarray(x, dtype=np.float64)).label for x in np.atleast_2d(res.X)]
        if res.X is not None
        else []
    )
    return {
        "algorithm": "pymoo NSGA-II",
        "pop_size": pop_size,
        "generations": generations,
        "seed": seed,
        "n_evaluated": len(evaluated),
        "grid_deg": cfg.screen_grid_deg,
        "hours": cfg.screen_hours,
        "step_s": cfg.screen_step_s,
        "bounds": {"lower": XL.tolist(), "upper": XU.tolist(), "polar_planes": list(POLAR_PLANES)},
        "final_population_front": final,
        "evaluated": evaluated,
    }


def verify(
    search: dict[str, Any], cfg: TradeConfig, max_sats: int = 216, min_ge6: float = 0.99, log: Any = print
) -> dict[str, Any]:
    """Re-evaluate the screening winners (and the Week 9 baseline) on the finer, longer grid."""
    cands = [
        m
        for m in search["evaluated"]
        if m.get("pareto") and m["n_sats"] <= max_sats and m["global"]["p_ge6"] >= min_ge6
    ]
    designs = {m["label"]: Design(**m["design"]) for m in cands}
    base = Design(1200.0, 55.0, 12, 14, 1, 6, 8)  # Week 9 baseline 55:168/12/1 + 87:48/6
    designs.setdefault(base.label, base)
    grid = Grid.build(cfg.final_grid_deg)
    ug = UtcGrid.build(TimeTag.from_iso(EPOCH), cfg.final_days * 86400.0, cfg.final_step_s)
    out = {}
    for lab, d in designs.items():
        log(f"verify {lab}")
        out[lab] = evaluate(d, grid, ug, cfg)
    return {
        "grid_deg": cfg.final_grid_deg,
        "days": cfg.final_days,
        "step_s": cfg.final_step_s,
        "baseline": base.label,
        "selection": {"max_sats": max_sats, "min_p_ge6_screening": min_ge6},
        "designs": out,
    }
