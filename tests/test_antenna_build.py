"""Antenna build outputs: geometry, fabrication file structure, packages."""

from __future__ import annotations

import math
import re
from pathlib import Path

from leo_pnt.antennas import build


def _area(poly: list[tuple[float, float]]) -> float:
    return 0.5 * abs(
        sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1], strict=True))
    )


def test_patch_outline_area_and_diagonals() -> None:
    side, t = 48.2, 3.5
    for diag in ("main", "anti"):
        poly = build.patch_outline(side, t, diag)
        assert len(poly) == 6
        assert math.isclose(_area(poly), side * side - t * t, rel_tol=1e-12)  # two triangles of t^2/2
    main = set(build.patch_outline(side, t, "main"))
    assert (-side / 2, -side / 2) not in main and (-side / 2, side / 2) in main
    anti = set(build.patch_outline(side, t, "anti"))
    assert (-side / 2, side / 2) not in anti and (-side / 2, -side / 2) in anti


def test_gerber_region_coordinates_round_trip() -> None:
    poly = build.patch_outline(48.2, 3.5, "anti")
    g = build.gerber_region([poly], "test")
    assert g.startswith("G04 test*") and "%MOMM*%" in g and g.rstrip().endswith("M02*")
    assert g.count("G36*") == g.count("G37*") == 1
    pts = [(int(x) / 1e6, int(y) / 1e6) for x, y in re.findall(r"X(-?\d+)Y(-?\d+)D0[12]\*", g)]
    assert pts[0] == pts[-1]  # closed contour
    assert {(round(x, 6), round(y, 6)) for x, y in pts} == {(round(x, 6), round(y, 6)) for x, y in poly}


def test_ground_clearance_and_drill() -> None:
    g = build.gerber_ground_with_clearance(70.0, (-12.1, 0.0), 4.2, "gnd")
    assert "%LPC*%" in g and g.count("G36*") == 2
    d = build.excellon([((-12.1, 0.0), 1.3), ((0.0, 0.0), 2.6), ((1.0, 1.0), 2.6)])
    assert "T1C1.300" in d and "T2C2.600" in d and d.rstrip().endswith("M30")
    assert d.count("\nX") == 3


def test_dxf_and_stl_are_well_formed() -> None:
    x = build.dxf([("A", [(0, 0), (1, 0), (1, 1)], True)], [("C", (0, 0), 1.0)])
    assert x.count("\nLINE\n") == 3 and x.count("\nCIRCLE\n") == 1 and x.rstrip().endswith("EOF")
    s = build.stl_bar_with_vertical_holes(100.0, 20.0, 5.0, [(-30.0, 6.0), (30.0, 6.0)], "bar")
    n_facets = s.count("facet normal")
    # 3 solid sections + 2 x 2 side rails = 7 boxes x 12 triangles
    assert n_facets == 7 * 12
    assert s.startswith("solid bar") and s.rstrip().endswith("endsolid bar")


def test_tuning_slope_sign() -> None:
    assert build.tuning_per_mm(1621.25e6, 48.2) < 0  # bigger patch -> lower frequency
    assert math.isclose(build.tuning_per_mm(1621.25e6, 48.2), -1621.25 / 48.2)


def test_wire_packages_contain_cut_lists() -> None:
    dp = {
        "loop_large_m": 2.366,
        "loop_small_m": 2.210,
        "radius_m": 0.003,
        "sense": "RHCP",
        "dims": {
            "loop0": {"length_m": 2.366, "diameter_m": 0.3144, "height_m": 0.7145},
            "loop1": {"length_m": 2.210, "diameter_m": 0.2936, "height_m": 0.6674},
        },
    }
    pk = build.qfh_package("qfh_test", dp, 137.5e6, "run")
    rd = pk.files["README.md"]
    assert "| large | 2366 | 314 | 714 | 2 × 314 | 2 × 869 |" in rd
    assert {"stl/spreader_large.stl", "dxf/spreader_small.dxf", "drawing.svg", "BOM.md"} <= set(pk.files)
    v = build.vdipole_package(
        "v", {"arm_m": 0.504, "angle_deg": 120.0, "gap_m": 0.04, "radius_m": 0.0015}, 137.5e6, "run"
    )
    assert "**504 mm**" in v.files["README.md"]


def test_array_factor_broadside_gain() -> None:
    import numpy as np

    from leo_pnt.antennas.array import array_factor, array_gain_dbi, grating_lobe_free_spacing_m

    f = 5020e6
    lam = 299792458.0 / f
    af = array_factor(2, 2, 0.6 * lam, f, np.array([np.pi / 2]), np.array([0.0]))
    assert abs(af[0] - 4.0) < 1e-9
    el = np.array([90.0, 60.0, 30.0])
    _, g = array_gain_dbi(el, np.array([7.0, 6.0, 3.0]), 2, 2, 0.6 * lam, f)
    assert abs(g[0] - (7.0 + 10 * np.log10(4))) < 1e-6
    assert g[2] < g[0]
    assert abs(grating_lobe_free_spacing_m(f) - lam) < 1e-12


def test_dual_feed_patch_package_has_two_feeds() -> None:
    import yaml

    from leo_pnt.antennas import build

    cfg = yaml.safe_load(Path("configs/antennas/openems_patch_iridium_dual.yaml").read_text(encoding="utf-8"))
    pk = build.patch_package(cfg["name"], cfg, None, "none")
    drl = pk.files["gerber/drill.drl"]
    assert drl.count("\n") > 10
    assert "hybrid" in pk.files["README.md"] and "corner cuts" in pk.files["README.md"]
    assert pk.files["gerber/bottom_copper.gbl"].count("G36*") == 3  # ground + two clearances
    assert any("hybrid" in b.item for b in pk.bom)
