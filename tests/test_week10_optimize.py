"""NSGA-II constellation search (pymoo, optional)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from leo_pnt.analysis.optimize import XL, XU, Design
from leo_pnt.analysis.trade_study import TradeConfig


def test_design_decoding_is_valid_walker() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.uniform(XL, XU)
        d = Design.decode(x)
        assert 800 <= d.altitude_km <= 1300
        assert 0 <= d.phasing_a < d.planes_a
        for s in d.shells():
            assert s.total % s.planes == 0
        assert d.n_sats == sum(s.total for s in d.shells())


def test_nsga2_runs_and_returns_pareto() -> None:
    pytest.importorskip("pymoo")
    from leo_pnt.analysis.optimize import run_nsga2

    cfg = dataclasses.replace(TradeConfig(), screen_grid_deg=20.0, screen_hours=1.0, screen_step_s=900.0)
    m = run_nsga2(cfg, pop_size=6, generations=2, seed=3, log=lambda *_: None)
    assert m["n_evaluated"] >= 6
    for d in m["evaluated"]:
        assert d["n_sats"] == Design(**d["design"]).n_sats


def test_verify_includes_baseline() -> None:
    from leo_pnt.analysis.optimize import verify

    cfg = dataclasses.replace(TradeConfig(), final_grid_deg=30.0, final_days=1 / 24, final_step_s=1800.0)
    m = verify({"evaluated": []}, cfg, log=lambda *_: None)
    assert m["baseline"] in m["designs"]
    assert m["designs"][m["baseline"]]["n_sats"] == 216
