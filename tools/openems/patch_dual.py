"""Dual-feed circularly polarised square patch (openEMS FDTD) fed through an ideal 90° hybrid.

Standalone (runs in the openEMS Python environment, like ``patch_fdtd.py``)::

    <openems-python> tools/openems/patch_dual.py --config configs/antennas/openems_patch_iridium_dual.yaml \
        --save week10_patch_iridium_dual [--side-mm ..] [--feed-mm ..] [--eps ..]

Model: square patch (no corner cuts), two 50 ohm probes on the x and y centre lines at the same
distance from the edge, finite ground and substrate as in ``patch_fdtd.py``. Two FDTD runs:
port 1 excited with port 2 terminated in 50 ohm, then the reverse. That gives the antenna's
2x2 S-matrix and each port's embedded far field. An ideal, lossless 90° branch-line hybrid
(4-port S-matrix, isolated port matched) is then connected in post-processing: the input
reflection, the power lost in the isolated port and the far field all follow from the network
equations. A real hybrid's loss, bandwidth and imbalance are not modelled (stated in the doc).

Why: a single-feed corner-cut patch is narrowband in axial ratio (about 1 %), and it is very
sensitive to milling and εr errors (docs/ANTENNAS.md). Two orthogonal feeds in quadrature
make the axial ratio depend on the hybrid's balance, not on a tuned mode split.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_fdtd import C0, EPS0, Z0, git_state, merge_close_lines

# ideal 3 dB 90° hybrid: port 1 input, 2 -> 0°, 3 -> -90°, 4 isolated (Pozar, branch-line)
S_HYB = -np.array([[0, 1j, 1, 0], [1j, 0, 0, 1], [1, 0, 0, 1j], [0, 1, 1j, 0]]) / np.sqrt(2)


def run_one(p: dict, sim_dir: Path, excite: int) -> dict:
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    f0, fc = p["f0_hz"], p["fc_hz"]
    L, h, G = p["side_mm"], p["h_mm"], p["ground_mm"]
    eps, tand = p["eps_r"], p["tan_d"]
    d = -L / 2 + p["feed_mm"]
    fdtd = openEMS(NrTS=p.get("max_timesteps", 200000), EndCriteria=p.get("end_criteria", 1e-5))
    fdtd.SetGaussExcite(f0, fc)
    fdtd.SetBoundaryCond(["MUR"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1e-3)
    res = C0 / (f0 + fc) / 1e-3 / p.get("cells_per_wavelength", 30)
    box = np.array([G + 2 * 80.0, G + 2 * 80.0, 160.0])
    mesh.AddLine("x", [-box[0] / 2, box[0] / 2])
    mesh.AddLine("y", [-box[1] / 2, box[1] / 2])
    mesh.AddLine("z", [-box[2] / 3, box[2] * 2 / 3])
    a = L / 2
    patch = csx.AddMetal("patch")
    patch.AddBox(priority=10, start=[-a, -a, h], stop=[a, a, h])
    fdtd.AddEdges2Grid(dirs="xy", properties=patch, metal_edge_res=res / 2)
    kappa = 2 * np.pi * f0 * EPS0 * eps * tand
    sub = csx.AddMaterial("substrate", epsilon=eps, kappa=kappa)
    sub.AddBox(priority=0, start=[-G / 2, -G / 2, 0], stop=[G / 2, G / 2, h])
    mesh.AddLine("z", np.linspace(0, h, p.get("substrate_cells", 4) + 1))
    gnd = csx.AddMetal("gnd")
    gnd.AddBox([-G / 2, -G / 2, 0], [G / 2, G / 2, 0], priority=10)
    fdtd.AddEdges2Grid(dirs="xy", properties=gnd)
    ports = [
        fdtd.AddLumpedPort(
            1, 50.0, [d, 0, 0], [d, 0, h], "z", 1.0 if excite == 0 else 0.0, priority=5, edges2grid="xy"
        ),
        fdtd.AddLumpedPort(
            2, 50.0, [0, d, 0], [0, d, h], "z", 1.0 if excite == 1 else 0.0, priority=5, edges2grid="xy"
        ),
    ]
    mesh.SmoothMeshLines("all", res, 1.4)
    merge_close_lines(mesh)
    nf2ff = fdtd.CreateNF2FFBox()
    fdtd.Run(str(sim_dir), cleanup=True, verbose=0)
    f = np.linspace(p["sweep_hz"][0], p["sweep_hz"][1], int(p["sweep_hz"][2]))
    for pt in ports:
        pt.CalcPort(str(sim_dir), f, ref_impedance=50.0)
    ainc = ports[excite].uf_inc
    s_col = np.array([pt.uf_ref / ainc for pt in ports])  # (2, nf): S_1k, S_2k
    theta = np.arange(0.0, 181.0, 2.0)
    phi = np.arange(0.0, 360.0, 10.0)
    f_ff = [float(x) for x in p["farfield_hz"]]
    ff = nf2ff.CalcNF2FF(str(sim_dir), f_ff, theta, phi, center=[0, 0, h * 1e-3])
    for pt in ports:
        pt.CalcPort(str(sim_dir), np.array(f_ff), ref_impedance=50.0)
    a_ff = ports[excite].uf_inc  # incident voltage wave at the far-field frequencies
    # per unit incident wave amplitude a (power |a|^2 / (2 * 50) convention cancels below)
    p_inc = np.real(ports[excite].P_inc)
    return {
        "f": f,
        "s_col": s_col,
        "theta": theta,
        "phi": phi,
        "f_ff": f_ff,
        "e_theta": np.array(ff.E_theta)
        / np.sqrt(p_inc)[:, None, None]
        * (a_ff / np.abs(a_ff))[:, None, None].conj(),
        "e_phi": np.array(ff.E_phi)
        / np.sqrt(p_inc)[:, None, None]
        * (a_ff / np.abs(a_ff))[:, None, None].conj(),
        "r": float(np.ravel(ff.r)[0]),
    }


def hybrid_network(s_ant: np.ndarray) -> tuple[complex, complex, np.ndarray]:
    """Input reflection, isolated-port wave and antenna incident waves for unit input power."""
    h = S_HYB
    s = h[1:3, 0]
    hh = h[1:3, 1:3]
    a23 = np.linalg.solve(np.eye(2) - s_ant @ hh, s_ant @ s)  # waves from antenna back into hybrid
    b23 = s + hh @ a23  # waves incident on the antenna ports
    b1 = h[0, 0] + h[0, 1:3] @ a23
    b4 = h[3, 0] + h[3, 1:3] @ a23
    return complex(b1), complex(b4), b23


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--save", required=True)
    for k in ("side_mm", "eps", "feed_mm"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    p = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))["params"]
    for k, key in (("side_mm", "side_mm"), ("eps", "eps_r"), ("feed_mm", "feed_mm")):
        if getattr(a, k) is not None:
            p[key] = getattr(a, k)
    p = {
        k: float(v) if k.endswith(("_hz", "_mm", "_r", "_d")) and not isinstance(v, (list, bool)) else v
        for k, v in p.items()
    }
    runs = []
    for ex in (0, 1):
        sim_dir = Path(tempfile.mkdtemp(prefix="leo_pnt_openems_dual_"))
        try:
            runs.append(run_one(p, sim_dir, ex))
        finally:
            shutil.rmtree(sim_dir, ignore_errors=True)
    f = runs[0]["f"]
    s_ant = np.stack([runs[0]["s_col"], runs[1]["s_col"]], axis=1)  # (2, 2, nf): S[i, k]
    gin, giso = [], []
    for k in range(f.size):
        b1, b4, _ = hybrid_network(s_ant[:, :, k])
        gin.append(b1)
        giso.append(b4)
    gin_db = 20 * np.log10(np.abs(np.array(gin)))
    band = (f >= p["band_hz"][0]) & (f <= p["band_hz"][1])
    m: dict[str, object] = {
        "feed": "dual probe + ideal 90 deg hybrid (post-processed)",
        "s11_port1_min_db": float(np.min(20 * np.log10(np.abs(s_ant[0, 0])))),
        "s11_port1_worst_in_band_db": float(np.max(20 * np.log10(np.abs(s_ant[0, 0][band])))),
        "s21_ports_max_in_band_db": float(np.max(20 * np.log10(np.abs(s_ant[1, 0][band])))),
        "hybrid_input_s11_worst_in_band_db": float(np.max(gin_db[band])),
        "isolated_port_power_max_in_band_db": float(np.max(20 * np.log10(np.abs(np.array(giso)[band])))),
    }
    th = runs[0]["theta"]
    el = 90 - th
    rows = []
    for j, fk in enumerate(runs[0]["f_ff"]):
        kf = int(np.argmin(np.abs(f - fk)))
        _, _, b23 = hybrid_network(s_ant[:, :, kf])
        best = None
        for sign in (1, -1):  # pick the hybrid output order that gives the design sense
            bb = b23 if sign == 1 else b23[::-1]
            eth = bb[0] * runs[0]["e_theta"][j] + bb[1] * runs[1]["e_theta"][j]
            eph = bb[0] * runs[0]["e_phi"][j] + bb[1] * runs[1]["e_phi"][j]
            er = (eth + 1j * eph) / np.sqrt(2)
            elh = (eth - 1j * eph) / np.sqrt(2)
            u = runs[0]["r"] ** 2 / (2 * Z0)
            g_r = 10 * np.log10(np.maximum(4 * np.pi * u * np.abs(er) ** 2, 1e-12))
            g_l = 10 * np.log10(np.maximum(4 * np.pi * u * np.abs(elh) ** 2, 1e-12))
            ar = 20 * np.log10(
                np.minimum(
                    (np.abs(er) + np.abs(elh)) / np.maximum(np.abs(np.abs(er) - np.abs(elh)), 1e-30), 1e6
                )
            )
            want = g_r if p.get("sense", "RHCP") == "RHCP" else g_l
            if best is None or want[0].mean() > best[0][0].mean():
                best = (want, g_r, g_l, ar, sign)
        assert best is not None
        _, g_r, g_l, ar, sign = best
        lin = 10 ** (g_r / 10)
        m[f"{fk / 1e6:.2f}MHz"] = {
            "g_rhcp_zenith_dbi": float(g_r[0].mean()),
            "g_lhcp_zenith_dbi": float(g_l[0].mean()),
            "ar_zenith_db": float(ar[0].mean()),
            "g_rhcp_azmean_dbi": {
                f"el{int(e)}": float(10 * np.log10(lin[i].mean()))
                for i, e in enumerate(el)
                if int(e) in (5, 10, 20, 30, 45, 60, 90)
            },
            "ar_azmean_db": {
                f"el{int(e)}": float(ar[i].mean())
                for i, e in enumerate(el)
                if int(e) in (10, 20, 30, 45, 60, 90)
            },
            "hybrid_output_order": "port1=0deg" if sign == 1 else "port2=0deg",
        }
        rows += [
            (
                fk,
                e,
                10 * np.log10(np.mean(10 ** (g_r[i] / 10))),
                10 * np.log10(np.mean(10 ** (g_l[i] / 10))),
                float(np.mean(ar[i])),
            )
            for i, e in enumerate(el)
        ]
    import datetime as dt

    d = root / "results" / f"{dt.date.today().isoformat()}_{a.save}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(
        yaml.safe_dump({"command": "tools/openems/patch_dual.py", "params": p}, sort_keys=False),
        encoding="utf-8",
    )
    meta = {
        "label": "SIMULATED",
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git": git_state(root),
        "tool": "openEMS FDTD",
        **m,
    }
    (d / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with (d / "s_params.csv").open("w", encoding="utf-8") as fh:
        fh.write("freq_hz,s11_db,s21_db,s22_db,hybrid_in_db\n")
        db = 20 * np.log10(np.abs(s_ant))
        for k in range(f.size):
            fh.write(f"{f[k]:.1f},{db[0, 0, k]:.4f},{db[1, 0, k]:.4f},{db[1, 1, k]:.4f},{gin_db[k]:.4f}\n")
    with (d / "pattern_azmean.csv").open("w", encoding="utf-8") as fh:
        fh.write("freq_hz,elevation_deg,g_rhcp_dbi,g_lhcp_dbi,ar_db\n")
        for r in rows:
            fh.write(f"{r[0]:.1f},{r[1]:.1f},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f}\n")
    print(json.dumps({"saved": str(d), **{k: v for k, v in m.items() if not isinstance(v, dict)}}, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
