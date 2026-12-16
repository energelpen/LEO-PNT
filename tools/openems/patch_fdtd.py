"""Full-wave FDTD check of the Iridium corner-truncated patch with openEMS (brief Section 15).

Runs in the separate openEMS Python environment (openEMS wheels exist for Python >= 3.13; the
project venv is 3.12), so this script is standalone and does not import ``leo_pnt``.

    <openems-python> tools/openems/patch_fdtd.py --config configs/antennas/openems_patch_iridium.yaml \
        --save week06_openems_patch_nominal [--side-mm 50.15] [--eps 3.38] [--feed-mm 17.2] [--trunc-mm 5.3]

Environment: ``CSXCAD_INSTALL_PATH`` must point at the folder containing CSXCAD.dll
(see docs/ANTENNAS.md, "openEMS install").

Model: square patch with two truncated corners on one diagonal, probe on the x centre line,
finite ground plane and substrate, PEC metal, substrate loss from tan(delta). Lumped 50 ohm port
from ground to patch at the probe. Outputs (results/<date>_<save>/, label SIMULATED):
S11 sweep, input impedance, realised RHCP/LHCP gain vs elevation (azimuth mean and cuts),
axial ratio vs elevation and vs frequency at zenith, metrics.json with the git commit.

Polarisation convention (same as leo_pnt.antennas.patterns): time dependence e^{jwt},
E_R = (E_theta + j E_phi)/sqrt(2) is RHCP for a wave travelling outwards.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml

C0 = 299792458.0
Z0 = 376.730313668
EPS0 = 8.8541878128e-12


def git_state(root: Path) -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except OSError:
        commit, dirty = "unknown", True
    return {"commit": commit, "dirty": dirty}


def merge_close_lines(mesh: object, tol_mm: float = 0.02) -> None:
    """Drop mesh lines closer than ``tol_mm`` to the previous one.

    Geometry snapping can put two lines a few micrometres apart (for example a truncation step
    landing next to a patch-edge line). The FDTD time step follows the smallest cell, so one such
    cell made a run 50x slower and stop at the step limit before it converged. The tolerance is
    below every intentional cell in these models, so it leaves converged designs unchanged.
    """
    for d in "xyz":
        lines = np.sort(np.asarray(mesh.GetLines(d)))  # type: ignore[attr-defined]
        keep = [lines[0]]
        for v in lines[1:]:
            if v - keep[-1] >= tol_mm:
                keep.append(v)
        mesh.SetLines(d, np.array(keep))  # type: ignore[attr-defined]


def simulate(p: dict, sim_dir: Path) -> dict:
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    f0, fc = p["f0_hz"], p["fc_hz"]
    L, t, h = p["side_mm"], p["trunc_mm"], p["h_mm"]
    G = p["ground_mm"]
    eps, tand = p["eps_r"], p["tan_d"]
    feed_x = -L / 2 + p["feed_mm"]

    fdtd = openEMS(NrTS=p.get("max_timesteps", 60000), EndCriteria=p.get("end_criteria", 1e-5))
    fdtd.SetGaussExcite(f0, fc)
    fdtd.SetBoundaryCond(["MUR"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1e-3)
    res = C0 / (f0 + fc) / 1e-3 / p.get("cells_per_wavelength", 25)
    box = np.array([G + 2 * 80.0, G + 2 * 80.0, 160.0])
    mesh.AddLine("x", [-box[0] / 2, box[0] / 2])
    mesh.AddLine("y", [-box[1] / 2, box[1] / 2])
    mesh.AddLine("z", [-box[2] / 3, box[2] * 2 / 3])

    patch = csx.AddMetal("patch")
    a = L / 2
    # Zero-thickness CSXCAD polygons were not picked up by the FDTD engine here (the patch did not
    # resonate), so the corner truncations are cut out of a square sheet with a staircase of
    # higher-priority air sheets; the FDTD mesh staircases a diagonal edge anyway.
    patch.AddBox(priority=10, start=[-a, -a, h], stop=[a, a, h])
    if p.get("shape", "truncated") != "square" and t > 0:
        air = csx.AddMaterial("cut", epsilon=1.0)
        n = int(p.get("staircase_steps", 12))
        sgn = -1.0 if p.get("truncate_diagonal", "main") == "anti" else 1.0
        for cx, cy in ((-a, -a * sgn), (a, a * sgn)):
            dx, dy = (1.0 if cx < 0 else -1.0), (1.0 if cy < 0 else -1.0)
            for i in range(n):
                w = t * (n - i) / n
                y0, y1 = cy + dy * t * i / n, cy + dy * t * (i + 1) / n
                air.AddBox(priority=20, start=[cx, y0, h], stop=[cx + dx * w, y1, h])
        # resolve every staircase step: the truncation (~5 mm) is far below the free-space cell size
        steps = np.linspace(0.0, t, n + 1)
        mesh.AddLine("x", np.concatenate([-a + steps, a - steps]))
        mesh.AddLine("y", np.concatenate([-a + steps, a - steps]))
    fdtd.AddEdges2Grid(dirs="xy", properties=patch, metal_edge_res=res / 2)

    kappa = 2 * np.pi * f0 * EPS0 * eps * tand
    sub = csx.AddMaterial("substrate", epsilon=eps, kappa=kappa)
    sub.AddBox(priority=0, start=[-G / 2, -G / 2, 0], stop=[G / 2, G / 2, h])
    mesh.AddLine("z", np.linspace(0, h, p.get("substrate_cells", 4) + 1))
    gnd = csx.AddMetal("gnd")
    gnd.AddBox([-G / 2, -G / 2, 0], [G / 2, G / 2, 0], priority=10)
    fdtd.AddEdges2Grid(dirs="xy", properties=gnd)

    port = fdtd.AddLumpedPort(1, 50.0, [feed_x, 0, 0], [feed_x, 0, h], "z", 1.0, priority=5, edges2grid="xy")
    mesh.SmoothMeshLines("all", res, 1.4)
    merge_close_lines(mesh)
    nf2ff = fdtd.CreateNF2FFBox()

    fdtd.Run(str(sim_dir), cleanup=True, verbose=0)

    f = np.linspace(p["sweep_hz"][0], p["sweep_hz"][1], int(p["sweep_hz"][2]))
    port.CalcPort(str(sim_dir), f)
    s11 = port.uf_ref / port.uf_inc
    zin = port.uf_tot / port.if_tot
    s11_db = 20 * np.log10(np.abs(s11))

    theta = np.arange(0.0, 181.0, 2.0)  # full sphere so Prad is the total radiated power
    phi = np.arange(0.0, 360.0, 10.0)
    f_ff = [float(x) for x in p["farfield_hz"]]
    ff = nf2ff.CalcNF2FF(str(sim_dir), f_ff, theta, phi, center=[0, 0, h * 1e-3])
    port.CalcPort(str(sim_dir), np.array(f_ff))
    p_inc = np.real(port.P_inc)
    out_ff = []
    for k, fk in enumerate(f_ff):
        eth, eph = ff.E_theta[k], ff.E_phi[k]  # (n_theta, n_phi), at radius ff.r
        er = (eth + 1j * eph) / np.sqrt(2)
        el_ = (eth - 1j * eph) / np.sqrt(2)
        u = ff.r**2 / (2 * Z0)
        g_r = 4 * np.pi * u * np.abs(er) ** 2 / p_inc[k]
        g_l = 4 * np.pi * u * np.abs(el_) ** 2 / p_inc[k]
        ar = (np.abs(er) + np.abs(el_)) / np.maximum(np.abs(np.abs(er) - np.abs(el_)), 1e-30)
        out_ff.append(
            {
                "freq_hz": fk,
                "g_rhcp_dbi": 10 * np.log10(np.maximum(g_r, 1e-12)),
                "g_lhcp_dbi": 10 * np.log10(np.maximum(g_l, 1e-12)),
                "ar_db": 20 * np.log10(np.minimum(ar, 1e6)),
                "prad_over_pinc": float(np.real(ff.Prad[k]) / p_inc[k]),
            }
        )
    return {"f": f, "s11_db": s11_db, "zin": zin, "theta": theta, "phi": phi, "ff": out_ff}


def summarise(p: dict, r: dict) -> dict:
    f, s = r["f"], r["s11_db"]
    band = (f >= p["band_hz"][0]) & (f <= p["band_hz"][1])
    below = s < -10
    edges = np.flatnonzero(np.diff(below.astype(int)))
    i_min = int(np.argmin(s))
    m: dict[str, object] = {
        "s11_min_db": float(s[i_min]),
        "f_s11_min_hz": float(f[i_min]),
        "s11_worst_in_band_db": float(np.max(s[band])),
        "s11_10db_band_hz": [float(f[e + 1]) for e in edges[:2]] if edges.size >= 2 else None,
        "band_covered_s11_10db": bool(np.all(s[band] < -10)),
    }
    th = r["theta"]
    el = 90 - th
    for blk in r["ff"]:
        g = blk["g_rhcp_dbi"]
        ar = blk["ar_db"]
        key = f"{blk['freq_hz'] / 1e6:.2f}MHz"
        lin = 10 ** (g / 10)
        m[key] = {
            "g_rhcp_zenith_dbi": float(g[0].mean()),
            "g_lhcp_zenith_dbi": float(blk["g_lhcp_dbi"][0].mean()),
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
            "radiated_over_incident": blk["prad_over_pinc"],
        }
    return m


def save(root: Path, name: str, p: dict, r: dict, m: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = root / "results" / f"{dt.date.today().isoformat()}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(
        yaml.safe_dump({"command": "tools/openems/patch_fdtd.py", "params": p}, sort_keys=False),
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
    with (d / "s11.csv").open("w", encoding="utf-8") as fh:
        fh.write("freq_hz,s11_db,zin_re_ohm,zin_im_ohm\n")
        for fi, si, zi in zip(r["f"], r["s11_db"], r["zin"], strict=True):
            fh.write(f"{fi:.1f},{si:.4f},{zi.real:.3f},{zi.imag:.3f}\n")
    el = 90 - r["theta"]
    with (d / "pattern_azmean.csv").open("w", encoding="utf-8") as fh:
        fh.write("freq_hz,elevation_deg,g_rhcp_dbi,g_lhcp_dbi,ar_db\n")
        for blk in r["ff"]:
            for i, e in enumerate(el):
                gr = 10 * np.log10(np.mean(10 ** (blk["g_rhcp_dbi"][i] / 10)))
                gl = 10 * np.log10(np.mean(10 ** (blk["g_lhcp_dbi"][i] / 10)))
                fh.write(f"{blk['freq_hz']:.1f},{e:.1f},{gr:.3f},{gl:.3f},{np.mean(blk['ar_db'][i]):.3f}\n")

    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    axs[0].plot(r["f"] / 1e6, r["s11_db"])
    axs[0].axvspan(p["band_hz"][0] / 1e6, p["band_hz"][1] / 1e6, color="0.85")
    axs[0].axhline(-10, color="k", ls="--", lw=0.6)
    axs[0].set_xlabel("Frequency [MHz]")
    axs[0].set_ylabel("S11 [dB]")
    for blk in r["ff"]:
        gr = 10 * np.log10(np.mean(10 ** (blk["g_rhcp_dbi"] / 10), axis=1))
        gl = 10 * np.log10(np.mean(10 ** (blk["g_lhcp_dbi"] / 10), axis=1))
        lbl = f"{blk['freq_hz'] / 1e6:.1f} MHz"
        axs[1].plot(el, gr, label=f"RHCP {lbl}")
        axs[1].plot(el, gl, ls=":", label=f"LHCP {lbl}")
        axs[2].plot(el, np.mean(blk["ar_db"], axis=1), label=lbl)
    axs[1].set_xlabel("Elevation [deg]")
    axs[1].set_ylabel("Realised gain, azimuth mean [dBi]")
    axs[2].set_xlabel("Elevation [deg]")
    axs[2].set_ylabel("Axial ratio, azimuth mean [dB]")
    axs[2].axhline(3, color="k", ls="--", lw=0.6)
    axs[2].set_ylim(0, 20)
    axs[1].set_xlim(0, 90)
    axs[2].set_xlim(0, 90)
    for ax in axs:
        ax.grid(True, alpha=0.3)
    axs[1].legend(fontsize=6)
    axs[2].legend(fontsize=6)
    fig.suptitle(
        f"{name}: openEMS FDTD, side {p['side_mm']:.2f} mm, feed {p['feed_mm']:.2f} mm, "
        f"trunc {p['trunc_mm']:.2f} mm, "
        f"εr {p['eps_r']:.2f}, ground {p['ground_mm']:.0f} mm  [SIMULATED]",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(d / "summary.png", dpi=110)
    plt.close(fig)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--save", required=True)
    for k in ("side_mm", "eps", "feed_mm", "trunc_mm"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    p = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))["params"]
    for k, key in (
        ("side_mm", "side_mm"),
        ("eps", "eps_r"),
        ("feed_mm", "feed_mm"),
        ("trunc_mm", "trunc_mm"),
    ):
        v = getattr(a, k)
        if v is not None:
            p[key] = v
    p = {
        k: (
            float(v)
            if isinstance(v, (int, float, str))
            and k.endswith(("_hz", "_mm", "_r", "_d"))
            and not isinstance(v, bool)
            else v
        )
        for k, v in p.items()
    }
    sim_dir = Path(tempfile.mkdtemp(prefix="leo_pnt_openems_"))
    try:
        r = simulate(p, sim_dir)
    finally:
        shutil.rmtree(sim_dir, ignore_errors=True)
    m = summarise(p, r)
    d = save(root, a.save, p, r, m)
    print(json.dumps({"saved": str(d), **{k: v for k, v in m.items() if not isinstance(v, dict)}}, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
