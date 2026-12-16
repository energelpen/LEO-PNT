"""Week 3: NEC2 wire antennas, analytic CP patch, pattern tables and link budget."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from leo_pnt.antennas import patch, wire
from leo_pnt.antennas.patterns import AntennaPattern, cp_from_fields, isotropic
from leo_pnt.channel.link_budget import (
    BOLTZMANN_DB,
    LinkParams,
    cn0_dbhz,
    compare_antennas,
    fspl_db,
    pass_geometry,
)
from leo_pnt.core.constants import C
from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import GeodeticPosition

pytest.importorskip("PyNEC")
F = 137.5e6


def test_cp_convention_axial_mode_helix_is_rhcp() -> None:
    """A right-handed axial-mode helix radiates RHCP along its axis (IEEE)."""
    fh = 1.5e9
    lam = C / fh
    r, pitch, n = lam / (2 * math.pi), 0.25 * lam, 6
    pts = [
        (r * math.cos(2 * math.pi * i / 24), r * math.sin(2 * math.pi * i / 24), 0.05 + pitch * i / 24)
        for i in range(24 * n + 1)
    ]
    ws = [wire.Wire((r, 0.0, 0.0), (r, 0.0, 0.05), 3, 5e-4)] + [
        wire.Wire(pts[i], pts[i + 1], 1, 5e-4) for i in range(len(pts) - 1)
    ]
    res = wire.simulate(
        wire.WireModel("helix", ws, [wire.Feed(0, 1)]), fh, wire.Ground("perfect"), sweep=(fh, fh, 1)
    )
    assert res.pattern.gain_dbi(90, 0, "RHCP") - res.pattern.gain_dbi(90, 0, "LHCP") > 5.0


def test_cp_from_fields_pure_states() -> None:
    fr, fl = cp_from_fields(np.array([1.0 + 0j]), np.array([-1j]))  # E_theta + j E_phi = 2
    assert fr[0] == pytest.approx(1.0) and fl[0] == pytest.approx(0.0)


def test_straight_dipole_textbook_values() -> None:
    lam = C / F
    m = wire.v_dipole(F, 0.24 * lam, angle_deg=180.0, radius_m=1e-3, height_m=0.0)
    res = wire.simulate(m, F, wire.Ground("free"), sweep=(0.85 * F, 1.15 * F, 61))
    f_res = res.freqs_hz[int(np.argmin(np.abs(res.z_in.imag)))]
    assert 0.93 * F < f_res < 1.02 * F  # resonance slightly below a full half wave
    g_max = float(np.max(res.pattern.g_total_dbi)) + res.pattern.meta["mismatch_loss_db"]  # directive gain
    assert g_max == pytest.approx(2.15, abs=0.3)  # half-wave dipole directivity
    assert res.efficiency == pytest.approx(1.0, abs=0.02)


def test_v_dipole_design_is_matched() -> None:
    m = wire.design_v_dipole(F)
    z, _, _ = wire.quick_eval(m, F)
    assert abs((z - 50) / (z + 50)) < 0.15
    assert 0.45 < m.params["arm_m"] < 0.56


@pytest.mark.parametrize("sense", ["RHCP", "LHCP"])
def test_qfh_design_circular_and_matched(sense: str) -> None:
    m = wire.design_qfh(F, sense=sense)
    z, gr, gl = wire.quick_eval(m, F)
    co, cx = (gr, gl) if sense == "RHCP" else (gl, gr)
    assert co > 2.0 and co - cx > 15.0
    assert 20 * math.log10(abs((z - 50) / (z + 50))) < -15.0
    big, small = m.params["loop_large_m"], m.params["loop_small_m"]
    assert 1.0 < big / small < 1.12


def test_turnstile_quadrature_sense() -> None:
    _, gr, gl = wire.quick_eval(wire.turnstile(F, 0.52, sense="RHCP"), F)
    assert gr - gl > 15.0
    _, gr, gl = wire.quick_eval(wire.turnstile(F, 0.52, sense="LHCP"), F)
    assert gl - gr > 15.0


def test_ground_kills_below_horizon_and_pattern_axes() -> None:
    res = wire.simulate(wire.v_dipole(F, 0.5), F, wire.Ground("perfect"), sweep=(F, F, 1))
    p = res.pattern
    assert p.el_deg[0] == 0.0 and p.el_deg[-1] == 90.0 and p.az_deg[-1] == 360.0
    # bisector points north; a horizontal V radiates its null-free broadside to the bisector,
    # so the low-elevation gain north vs east differs (pattern is not azimuth-symmetric)
    assert np.ptp(p.g_total_dbi[np.searchsorted(p.el_deg, 20)]) > 1.0


def test_patch_design_equations() -> None:
    d = patch.design_patch(1621.25e6, patch.RO4003C)
    assert patch.resonant_freq(d.side_m, d.sub) == pytest.approx(1621.25e6, rel=1e-9)
    assert abs(d.z_in(np.array([d.freq_hz]))[0] - 50.0) < 0.01
    assert d.axial_ratio_broadside_db(np.array([d.freq_hz]))[0] < 0.5
    assert 0.0 < d.trunc_m < 0.2 * d.side_m
    fr4 = patch.design_patch(1621.25e6, patch.FR4)
    assert fr4.eff_rad < d.eff_rad  # lossy FR-4
    assert fr4.side_m < d.side_m  # higher eps_r -> smaller patch
    s = patch.sensitivity(d)
    assert s["df_per_side_mm_hz"] < 0 and s["df_per_eps_0p2_hz"] < 0
    p = d.pattern()
    assert p.gain_dbi(90, 0, "RHCP") - p.gain_dbi(90, 0, "LHCP") > 20
    assert p.gain_dbi(90, 0) > p.gain_dbi(10, 0)


def test_pattern_io_and_polarization(tmp_path: Path) -> None:
    p = isotropic(F)
    assert p.gain_dbi(45, 123) == pytest.approx(0.0)
    assert p.gain_dbi(45, 123, "LINEAR") == pytest.approx(-3.0103, abs=1e-3)
    p.save(tmp_path / "iso")
    q = AntennaPattern.load(tmp_path / "iso")
    assert np.array_equal(q.g_rhcp_dbi, p.g_rhcp_dbi) and q.freq_hz == F
    p.to_csv(tmp_path / "iso.csv")
    assert (tmp_path / "iso.csv").read_text().startswith("el_deg,az_deg")


def test_link_budget_values() -> None:
    assert float(fspl_db(1.0e6, F)) == pytest.approx(20 * math.log10(4 * math.pi * 1e6 * F / C))
    lk = LinkParams("t", F, 10.0, "RHCP", t_ant_k=290.0, rx_noise_figure_db=0.0, misc_loss_db=0.0)
    c = float(cn0_dbhz(np.array([1e6]), np.array([45.0]), np.array([0.0]), isotropic(F), lk)[0])
    assert c == pytest.approx(10.0 - float(fspl_db(1e6, F)) - BOLTZMANN_DB - 10 * math.log10(290.0))


def test_pass_comparison_ranks_antennas(orbcomm_tles: list, greenwich: GeodeticPosition) -> None:
    geom = pass_geometry(orbcomm_tles, greenwich, TimeTag.from_iso("2026-12-16T06:00:00Z"), 6 * 3600, 30.0)
    lk = LinkParams("t", F, 12.0)
    plus3 = isotropic(F)
    plus3.g_rhcp_dbi = plus3.g_rhcp_dbi + 3.0
    tab = compare_antennas(geom, {"iso": isotropic(F), "iso+3": plus3}, lk)
    assert tab["iso+3"]["mean_cn0_dbhz"] - tab["iso"]["mean_cn0_dbhz"] == pytest.approx(3.0)
    assert tab["iso"]["visible_samples"] > 0
