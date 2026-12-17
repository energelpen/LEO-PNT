"""Build outputs for every antenna design (brief Section 15): drawings, fabrication files, cut lists.

``leo-pnt antenna build configs/antennas/<name>.yaml`` writes ``hardware/antennas/<name>/``:

* milled patches: Gerber RS-274X (top copper, bottom copper, board outline), Excellon drill file
  for the coax probe, DXF (R12, mm), a dimensioned drawing (SVG + PDF), stack-up and build notes;
* wire antennas: cut list, a dimensioned drawing, DXF templates and a printable STL spacer/former,
  balun/matching notes and assembly steps;
* every design: NanoVNA tuning steps (what to trim and by how much per MHz) and a BOM with rough
  costs (ASSUMPTIONS, typical hobby prices, for planning only).

Dimensions come from the config (the simulated design); nothing here is a measured result.
Writers are minimal and dependency-free (Gerber/Excellon/DXF/STL are plain text formats).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Pt = tuple[float, float]


# ----------------------------------------------------------------------------- geometry
def patch_outline(side_mm: float, trunc_mm: float, diagonal: str = "anti") -> list[Pt]:
    """Square patch centred at the origin with two opposite corners cut (right isosceles legs ``trunc``).

    ``main`` cuts the (-,-) and (+,+) corners, ``anti`` cuts (-,+) and (+,-), as in
    ``tools/openems/patch_fdtd.py``."""
    a, t = side_mm / 2, trunc_mm
    if t <= 0:
        return [(-a, -a), (a, -a), (a, a), (-a, a)]
    if diagonal == "main":
        return [(-a + t, -a), (a, -a), (a, a - t), (a - t, a), (-a, a), (-a, -a + t)]
    return [(-a, -a), (a - t, -a), (a, -a + t), (a, a), (-a + t, a), (-a, a - t)]


def square(side_mm: float) -> list[Pt]:
    a = side_mm / 2
    return [(-a, -a), (a, -a), (a, a), (-a, a)]


# ----------------------------------------------------------------------------- Gerber / Excellon
def _g(v: float) -> str:
    """Gerber coordinate, format 4.6 mm, leading zeros omitted."""
    return str(round(v * 1e6))


def gerber_region(polys: Sequence[Sequence[Pt]], comment: str, polarity_dark: bool = True) -> str:
    lines = [
        f"G04 {comment}*",
        "%FSLAX46Y46*%",
        "%MOMM*%",
        "%LPD*%" if polarity_dark else "%LPC*%",
        "G01*",
    ]
    for poly in polys:
        lines.append("G36*")
        x0, y0 = poly[0]
        lines.append(f"X{_g(x0)}Y{_g(y0)}D02*")
        for x, y in [*poly[1:], poly[0]]:
            lines.append(f"X{_g(x)}Y{_g(y)}D01*")
        lines.append("G37*")
    lines.append("M02*")
    return "\n".join(lines) + "\n"


def gerber_ground_with_clearance(
    ground_mm: float, hole: Pt | Sequence[Pt], clear_d_mm: float, comment: str
) -> str:
    """Solid square ground with a circular clearance (anti-pad) around each probe."""
    holes: list[Pt] = (
        [(float(hole[0]), float(hole[1]))]  # type: ignore[arg-type]
        if isinstance(hole[0], (int, float))
        else [(float(h[0]), float(h[1])) for h in hole]  # type: ignore[index]
    )
    body = gerber_region([square(ground_mm)], comment).replace("M02*\n", "")
    n = 48
    r = clear_d_mm / 2
    clear = ["%LPC*%"]
    for hx, hy in holes:
        circ = [
            (hx + r * math.cos(2 * math.pi * k / n), hy + r * math.sin(2 * math.pi * k / n)) for k in range(n)
        ]
        clear += ["G36*", f"X{_g(circ[0][0])}Y{_g(circ[0][1])}D02*"]
        clear += [f"X{_g(x)}Y{_g(y)}D01*" for x, y in [*circ[1:], circ[0]]]
        clear += ["G37*"]
    clear += ["M02*"]
    return body + "\n".join(clear) + "\n"


def gerber_outline(poly: Sequence[Pt], comment: str) -> str:
    lines = [f"G04 {comment}*", "%FSLAX46Y46*%", "%MOMM*%", "%ADD10C,0.100000*%", "D10*", "G01*"]
    x0, y0 = poly[0]
    lines.append(f"X{_g(x0)}Y{_g(y0)}D02*")
    lines += [f"X{_g(x)}Y{_g(y)}D01*" for x, y in [*poly[1:], poly[0]]]
    lines.append("M02*")
    return "\n".join(lines) + "\n"


def excellon(holes: Sequence[tuple[Pt, float]]) -> str:
    tools: dict[float, int] = {}
    for _, d in holes:
        tools.setdefault(round(d, 3), len(tools) + 1)
    lines = ["M48", "METRIC,TZ"]
    lines += [f"T{i}C{d:.3f}" for d, i in tools.items()]
    lines.append("%")
    for d, i in tools.items():
        lines.append(f"T{i}")
        lines += [f"X{x:.3f}Y{y:.3f}" for (x, y), dd in holes if round(dd, 3) == d]
    lines.append("M30")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- DXF (R12) and STL
def dxf(
    polylines: Sequence[tuple[str, Sequence[Pt], bool]], circles: Sequence[tuple[str, Pt, float]] = ()
) -> str:
    """Minimal ASCII DXF R12: closed/open polylines as LINE entities, circles; units mm."""
    out = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$INSUNITS",
        "70",
        "4",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "ENTITIES",
    ]
    for layer, pts, closed in polylines:
        seq = [*pts, pts[0]] if closed else list(pts)
        for (x1, y1), (x2, y2) in itertools.pairwise(seq):
            out += [
                "0",
                "LINE",
                "8",
                layer,
                "10",
                f"{x1:.4f}",
                "20",
                f"{y1:.4f}",
                "11",
                f"{x2:.4f}",
                "21",
                f"{y2:.4f}",
            ]
    for layer, (x, y), r in circles:
        out += ["0", "CIRCLE", "8", layer, "10", f"{x:.4f}", "20", f"{y:.4f}", "40", f"{r:.4f}"]
    out += ["0", "ENDSEC", "0", "EOF"]
    return "\n".join(out) + "\n"


def stl_bar_with_vertical_holes(
    length: float, width: float, thick: float, holes: Sequence[tuple[float, float]], name: str
) -> str:
    """ASCII STL (mm) of a flat bar along x with square vertical through-holes ``(x_centre, size)``.

    Built from touching boxes (solid sections between holes, side rails beside each hole);
    slicers merge them into one part."""
    tris: list[tuple[tuple[float, float, float], ...]] = []

    def box(x0: float, x1: float, y0: float, y1: float) -> None:
        z0, z1 = 0.0, thick
        v = [
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ]
        faces = [
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 0, 4),
            (3, 4, 7),
        ]
        tris.extend((v[a], v[b], v[c]) for a, b, c in faces)

    x = -length / 2
    for xc, sz in sorted(holes):
        if xc - sz / 2 > x:
            box(x, xc - sz / 2, -width / 2, width / 2)
        box(xc - sz / 2, xc + sz / 2, -width / 2, -sz / 2)
        box(xc - sz / 2, xc + sz / 2, sz / 2, width / 2)
        x = xc + sz / 2
    if length / 2 > x:
        box(x, length / 2, -width / 2, width / 2)
    lines = [f"solid {name}"]
    for t in tris:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [f"      vertex {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}" for q in t]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- BOM / docs
@dataclass
class BomLine:
    item: str
    qty: str
    usd: float
    note: str = ""


@dataclass
class BuildPackage:
    name: str
    files: dict[str, str | bytes] = field(default_factory=dict)  # relative path -> text or binary
    bom: list[BomLine] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def bom_md(self) -> str:
        rows = ["| Item | Qty | Rough cost (USD, ASSUMPTION) | Note |", "|---|---|---|---|"]
        rows += [f"| {b.item} | {b.qty} | {b.usd:.0f} | {b.note} |" for b in self.bom]
        rows.append(f"| **Total** | | **{sum(b.usd for b in self.bom):.0f}** | |")
        return "\n".join(rows) + "\n"

    def write(self, root: Path) -> Path:
        d = root / "hardware" / "antennas" / self.name
        d.mkdir(parents=True, exist_ok=True)
        for rel, text in self.files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(text, bytes):
                p.write_bytes(text)
            else:
                p.write_text(text, encoding="utf-8", newline="\n")
        return d


def _f(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def tuning_per_mm(freq_hz: float, length_mm: float) -> float:
    """Resonance shift [MHz] per +1 mm of a resonant length (f ∝ 1/L)."""
    return -freq_hz / 1e6 / length_mm


# ----------------------------------------------------------------------------- drawings
def _drawing(draw: Any, title: str, files: dict[str, str | bytes], stem: str) -> None:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.27, 8.27))
    draw(ax)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.2)
    for ext in ("svg", "pdf"):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, bbox_inches="tight")
        files[f"{stem}.{ext}"] = buf.getvalue().decode("utf-8") if ext == "svg" else buf.getvalue()
    plt.close(fig)


def _dim(ax: Any, p1: Pt, p2: Pt, text: str, off: Pt = (0.0, 0.0)) -> None:
    a = (p1[0] + off[0], p1[1] + off[1])
    b = (p2[0] + off[0], p2[1] + off[1])
    ax.annotate("", a, b, arrowprops={"arrowstyle": "<->", "lw": 0.8})
    ax.text(
        (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, text, fontsize=8, ha="center", va="bottom", backgroundcolor="w"
    )


# ----------------------------------------------------------------------------- patch package
SMA_PIN_DRILL_MM = 1.3  # 4-hole flange SMA centre pin (check your connector's datasheet)
SMA_CLEAR_D_MM = 4.2  # ground-plane clearance around the pin (PTFE insulator diameter)
SMA_HOLE_PITCH_MM = 8.64  # flange screw-hole square pitch (typical 12.7 mm flange)
SMA_HOLE_DRILL_MM = 2.6


def patch_package(
    name: str, cfg: dict[str, Any], metrics: dict[str, Any] | None, results_dir: str
) -> BuildPackage:
    p = cfg["params"]
    side, t, g = float(p["side_mm"]), float(p.get("trunc_mm", 0.0)), float(p["ground_mm"])
    diag = str(p.get("truncate_diagonal", "main"))
    feed = (-side / 2 + float(p["feed_mm"]), 0.0)
    dual = cfg.get("type") == "openems_patch_dual"
    feeds = [feed, (0.0, -side / 2 + float(p["feed_mm"]))] if dual else [feed]
    f0 = float(p["f0_hz"])
    sub = cfg.get("substrate", {"name": "RO4003C (Rogers)", "copper_um": 35})
    pk = BuildPackage(name)
    outline = patch_outline(side, t, diag)
    pk.files["gerber/top_copper.gtl"] = gerber_region(
        [outline], f"{name} patch copper, mm, origin = patch centre"
    )
    pk.files["gerber/bottom_copper.gbl"] = gerber_ground_with_clearance(
        g, feeds, SMA_CLEAR_D_MM, f"{name} ground plane with probe clearance"
    )
    pk.files["gerber/board_outline.gko"] = gerber_outline(square(g), f"{name} board outline {g} x {g} mm")
    hp = SMA_HOLE_PITCH_MM / 2
    mount = [
        ((fx + dx, fy + dy), SMA_HOLE_DRILL_MM) for fx, fy in feeds for dx in (-hp, hp) for dy in (-hp, hp)
    ]
    pk.files["gerber/drill.drl"] = excellon([*((f, SMA_PIN_DRILL_MM) for f in feeds), *mount])
    pk.files["dxf/patch.dxf"] = dxf(
        [("PATCH", outline, True), ("BOARD", square(g), True)],
        [("FEED", f, SMA_PIN_DRILL_MM / 2) for f in feeds]
        + [("GND_CLEAR", f, SMA_CLEAR_D_MM / 2) for f in feeds]
        + [("MOUNT", c, d / 2) for c, d in mount],
    )

    def draw(ax: Any) -> None:
        bx = [*square(g), square(g)[0]]
        ax.plot([q[0] for q in bx], [q[1] for q in bx], "k-", lw=0.8)
        ol = [*outline, outline[0]]
        ax.fill([q[0] for q in ol], [q[1] for q in ol], color="#d9a441", alpha=0.6)
        ax.plot([q[0] for q in ol], [q[1] for q in ol], "k-", lw=1)
        for k, f in enumerate(feeds):
            ax.plot(*f, "ro")
            if dual:
                ax.annotate(f"feed {'A (0°)' if k == 0 else 'B (−90°)'}", f, (f[0] + 2, f[1] + 2), fontsize=8)
        a = side / 2
        _dim(ax, (-a, -a), (a, -a), f"{side:.2f} mm", (0, -6))
        _dim(ax, (-g / 2, -g / 2), (g / 2, -g / 2), f"board {g:.1f} mm", (0, -3))
        _dim(ax, (-a, 0), feed, f"feed {p['feed_mm']:.2f} mm from edge", (0, 4))
        if t > 0:
            ax.text(0, a + 3, f"corners cut: {t:.2f} mm legs ({diag} diagonal)", ha="center", fontsize=8)
        ax.set_xlabel("x [mm] (origin = patch centre; view from the patch side)")

    _drawing(draw, f"{name}: top copper (patch) on {sub['name']}, h = {p['h_mm']} mm", pk.files, "drawing")
    shift = tuning_per_mm(f0, side)
    gm = ""
    if metrics:
        bands = {k: v for k, v in metrics.items() if isinstance(v, dict) and "ar_zenith_db" in v}
        gm = "\n".join(
            f"| {k} | {v['ar_zenith_db']:.2f} dB | {v['g_rhcp_zenith_dbi']:.2f} dBi |"
            for k, v in bands.items()
        )
    co = str(cfg.get("polarization", "RHCP"))
    sweep = p.get("sweep_hz") or [0.9 * f0, 1.1 * f0]
    sw0, sw1 = float(sweep[0]) / 1e9, float(sweep[1]) / 1e9
    if dual:
        vna_shape = """- Measure each feed on its own, with the other feed terminated in 50 Ω (not through the
  hybrid): each should show one dip near the design centre, and the two dips should match.
  Then measure the hybrid input with both feeds connected: it looks well matched even when the
  feeds are not, because reflections go to the isolated port, so judge the match per feed."""
        vna_ar = f"""- **Feed position** sets the match depth: moving a probe 1 mm toward the patch centre
  lowers its input resistance. The simulated design value is {float(p["feed_mm"]):.1f} mm from the edge."""
    else:
        vna_shape = """- A single-feed corner-cut patch shows a broad dip, often with two shallow minima
  (its two orthogonal modes)."""
        vna_ar = """- **Corner cuts** set the mode split, and with it the axial ratio. Change them only in
  0.1 mm steps, and only on both cut corners equally."""
    if dual:
        feed_txt = f"""- Feeds: two 4-hole flange SMAs on the ground side.
  Feed A at x = {feeds[0][0]:+.2f} mm, y = 0; feed B at x = 0, y = {feeds[1][1]:+.2f} mm
  (both {p["feed_mm"]:.2f} mm from their edge, on the centre
  lines). Connect them to the two outputs of a 90° hybrid coupler for this band: feed A to the
  0° output, feed B to the −90° output gives {co} (as simulated); swapping them gives the opposite
  sense. Terminate the hybrid's isolated port in 50 Ω: reflections from the patch end up there.
  Use equal-length cables from the hybrid to the two feeds (a length error is a phase error).
- Polarization: {co}, set by the hybrid phasing. The patch is square with no corner cuts."""
    else:
        feed_txt = f"""- Feed: 4-hole flange SMA on the ground side. Its centre pin goes through the
  {SMA_PIN_DRILL_MM} mm hole and is soldered to the patch at x = {feed[0]:+.2f} mm, y = 0
  ({p["feed_mm"]:.2f} mm from the patch edge, on the centre line). Check the pin, insulator and
  flange sizes against your connector's datasheet; the drill file assumes typical values.
- Polarization: {co}. The corner cut on the {diag} diagonal sets the sense; cutting the other
  diagonal gives the opposite sense."""
    readme = f"""# {name}: build package (SIMULATED design, not yet built or measured)

Source design: `{cfg.get("_path", "")}`, simulated in `results/{results_dir}` (openEMS FDTD).
Every number below is from that simulation or from the config. Nothing here is measured.

## Stack-up
- Substrate: {sub["name"]}, thickness {p["h_mm"]} mm, εr {p["eps_r"]} (assumed in the simulation),
  tan δ {p["tan_d"]}. Copper {sub.get("copper_um", 35)} µm both sides.
- Top: patch copper only. Bottom: full ground plane ({g:.1f} × {g:.1f} mm), with a
  {SMA_CLEAR_D_MM} mm clearance around the probe.
{feed_txt}

## Files
- `gerber/top_copper.gtl`, `gerber/bottom_copper.gbl`, `gerber/board_outline.gko`,
  `gerber/drill.drl` (RS-274X / Excellon, mm, origin = patch centre).
- `dxf/patch.dxf` (mm, layers PATCH, BOARD, FEED, GND_CLEAR, MOUNT), for a CNC mill.
- `drawing.svg`, `drawing.pdf`: dimensioned drawing.

## Simulated performance at zenith
| Frequency | Axial ratio | {co} gain |
|---|---|---|
{gm}

## Milling and assembly
1. Measure the board thickness with calipers. If it differs from {p["h_mm"]} mm, stop: the
   design must be re-simulated for the real thickness.
2. Mill the top copper with an isolation path around the patch and remove the copper outside
   it. Do not mill the ground side except the {SMA_CLEAR_D_MM} mm probe clearance.
3. Measure the milled patch side and corner cuts with calipers (to 0.05 mm) and write them down.
4. Drill the probe and flange holes. Fit the SMA from the ground side, solder the flange to the
   ground and the pin to the patch with a small, flat joint.

## NanoVNA tuning
- Calibrate SOL at the end of the cable you will use. Measure S11 from {sw0:.2f} to {sw1:.2f} GHz.
{vna_shape} The design centre is {f0 / 1e6:.2f} MHz.
- **Size**: the resonance moves about {shift:.1f} MHz per +1 mm of patch side. Trimming copper
  from all four edges evenly raises the frequency. Copper tape on the edges lowers it.
{vna_ar}
- A NanoVNA cannot measure axial ratio. Check it by receiving a known carrier with a linear
  test antenna rotated in 45° steps (the level should vary by less than 3 dB), or compare
  the RHCP and LHCP signal strengths from real satellite signals.
- Save every sweep as a Touchstone `.s1p` in `data/antenna_measurements/` and log it as REAL DATA.

## Tolerance warning
{TOL_DUAL if dual else TOL_SINGLE}
"""
    pk.files["README.md"] = readme
    pk.bom = [
        BomLine(
            f"{sub['name']} board, {g:.0f} × {g:.0f} mm, {p['h_mm']} mm", "1", 25, "sample/offcut prices vary"
        ),
        BomLine("SMA female, 4-hole flange, PCB mount", str(len(feeds)), 3),
        BomLine("SMA–SMA or SMA–N cable to the LNA, low loss, 0.5 m", "1", 12),
        BomLine(
            "L-band LNA with a band filter (bias-tee powered)", "1", 35, "the filter must pass this band"
        ),
        BomLine("Radome: plastic enclosure, no metal above the patch", "1", 8),
    ]
    if dual:
        pk.bom += [
            BomLine("90° hybrid coupler covering the band, SMA", "1", 30, "check its band and phase balance"),
            BomLine("50 Ω SMA termination (hybrid isolated port)", "1", 4),
            BomLine("Matched pair of short SMA cables, hybrid to feeds", "2", 10, "equal length"),
        ]
    pk.files["BOM.md"] = f"# {name}: bill of materials\n\n" + pk.bom_md()
    return pk


TOL_SINGLE = """See `docs/ANTENNAS.md`. Single-feed CP patches are narrowband in axial ratio: ±0.1 mm on the
side or ±0.05 on εr can push the in-band axial ratio over 3 dB."""
TOL_DUAL = """See `docs/ANTENNAS.md`. With a dual feed the axial ratio comes from the hybrid's phase and
amplitude balance, not from the patch dimensions, so build errors mainly shift the match.
A 1 dB amplitude imbalance alone gives about 1 dB axial ratio; a 10° phase error alone about 1.5 dB."""


# ----------------------------------------------------------------------------- wire packages
TUBE_GAP_NOTE = "Measure lengths along the conductor centre line; add 2 × the bend allowance of your tube."


def qfh_package(
    name: str, dp: dict[str, Any], freq_hz: float, results_dir: str, mast_d_mm: float = 32.0
) -> BuildPackage:
    pk = BuildPackage(name)
    rows = []
    stls = {}
    tube_d = 2 * float(dp["radius_m"]) * 1e3
    for key, lab in (("loop0", "large"), ("loop1", "small")):
        d = dp["dims"][key]
        dia, h, ln = d["diameter_m"] * 1e3, d["height_m"] * 1e3, d["length_m"] * 1e3
        leg = math.sqrt(h * h + (math.pi * dia / 2) ** 2)
        rows.append((lab, ln, dia, h, leg))
        hole = tube_d + 0.4
        stls[lab] = stl_bar_with_vertical_holes(
            dia + 3 * tube_d,
            max(mast_d_mm + 8, 14.0),
            8.0,
            [(-dia / 2, hole), (0.0, mast_d_mm + 0.4), (dia / 2, hole)],
            f"qfh_{lab}_spreader",
        )
        pk.files[f"stl/spreader_{lab}.stl"] = stls[lab]
        pk.files[f"dxf/spreader_{lab}.dxf"] = dxf(
            [
                (
                    "BAR",
                    [
                        (-(dia + 3 * tube_d) / 2, -6),
                        ((dia + 3 * tube_d) / 2, -6),
                        ((dia + 3 * tube_d) / 2, 6),
                        (-(dia + 3 * tube_d) / 2, 6),
                    ],
                    True,
                )
            ],
            [
                ("HOLE", (-dia / 2, 0), hole / 2),
                ("HOLE", (dia / 2, 0), hole / 2),
                ("MAST", (0, 0), (mast_d_mm + 0.4) / 2),
            ],
        )
    shift = tuning_per_mm(freq_hz, rows[0][1])
    dz = 15.0  # wire.qfh feed_dz_m default
    cut = "\n".join(
        f"| {lab} | {ln:.0f} | {dia:.0f} | {h:.0f} | 2 × {dia:.0f} | 2 × {leg:.0f} |"
        for lab, ln, dia, h, leg in rows
    )
    spread = "\n".join(
        f"| {k} | {k * rows[0][3] / 4:.0f} | {k * rows[1][3] / 4:.0f} | {k * 45} |" for k in range(5)
    )
    pk.files["README.md"] = f"""# {name}: build package (SIMULATED design, NEC2; not yet built or measured)

Source design: `results/{results_dir}` (loop lengths tuned in NEC2 for match and zenith
circularity at {freq_hz / 1e6:.2f} MHz, {dp["sense"]}). {TUBE_GAP_NOTE}

## Cut list (mm)
Each loop: two horizontal radials across the mast (top and bottom), and two helical legs
that each make a half turn.

| Loop | Total length | Diameter D | Height H | Horizontals | Helical legs |
|---|---|---|---|---|---|
{cut}

Conductor: {tube_d:.0f} mm copper or aluminium tube (as simulated). Thinner wire changes the
resonance: re-run `leo-pnt antenna sim` with the real radius before cutting.

## Former / jig
- Mast: {mast_d_mm:.0f} mm PVC pipe (ASSUMPTION; any non-metallic mast works).
- Spreaders: print `stl/spreader_large.stl` ×5 and `stl/spreader_small.stl` ×5 (PETG or ASA
  for UV), or cut them from the DXF. Holes are {tube_d + 0.4:.1f} mm for the tube and
  {mast_d_mm + 0.4:.1f} mm for the mast.
- The spreaders are longer than most printer beds (about {rows[0][2] + 3 * tube_d:.0f} mm). Print
  each one in two halves joined at the mast, or cut them from 6 mm plywood or acrylic using the
  DXF.
- The small loop's top radial sits {dz:.0f} mm below the large loop's, as simulated, so the two
  feed points do not touch.
- Spreader positions, measured down from each loop's own top radial:

| Step | Large loop z [mm] | Small loop z [mm] | Rotation [deg] |
|---|---|---|---|
{spread}

  For {dp["sense"]} the helix turns counter-clockwise going down, seen from above, and the
  small loop sits 90° clockwise from the large one. This mirrors the NEC2 base geometry, so
  check the sense against `leo_pnt/antennas/wire.py::qfh` before you start.

## Feed and balun
- Both loops are fed in parallel at the top: the coax shield goes to one side of both top
  radials, and the centre to the other side.
- Run the coax down inside the mast, or taped along one leg of the large loop ("infinite
  balun"), so no common-mode current flows on the outside of the shield.
- Simulated Z_in at the design frequency is close to 50 Ω (see `docs/ANTENNAS.md`), so no
  matching network is planned. Add 3–4 ferrite clamp-on beads on the coax below the antenna.

## Assembly
1. Cut and bend the tubes. Keep the bend radius small and the same for every bend.
2. Slide the spreaders onto the mast at the heights above, and rotate each one 45° from the
   one above.
3. Thread the helical legs through the spreader holes. Close each loop at the bottom radial
   (solder or crimp).
4. Make the top feed connections, weatherproof them, and fit the ferrite beads.

## NanoVNA tuning
- Sweep 124–151 MHz. The design dip is at {freq_hz / 1e6:.2f} MHz.
- The resonance moves about {shift:.2f} MHz per +1 mm of loop length. Lengthening a loop
  lowers the frequency; shortening raises it.
- Change both loops by the same percentage, because their ratio sets the circularity.
- Measure on the roof at the final height, since nearby metal and the roof move the dip.
  Save the `.s1p` as REAL DATA.
"""
    pk.bom = [
        BomLine(
            f"{tube_d:.0f} mm copper tube (soft, coil)", f"{sum(r[1] for r in rows) / 1e3 + 0.5:.1f} m", 30
        ),
        BomLine(f"{mast_d_mm:.0f} mm PVC pipe, 1.5 m", "1", 6),
        BomLine("3D-printed spreaders (PETG/ASA)", "10", 5),
        BomLine("RG-58 or better coax + N/SMA connector, 10 m", "1", 20),
        BomLine("Clamp-on ferrite beads", "4", 6),
        BomLine("VHF LNA + 137 MHz band filter", "1", 30, "optional, at the antenna"),
    ]
    pk.files["BOM.md"] = f"# {name}: bill of materials\n\n" + pk.bom_md()

    def draw(ax: Any) -> None:
        for k, ((lab, _ln, dia, h, _leg), c) in enumerate(zip(rows, ("tab:blue", "tab:orange"), strict=True)):
            z0 = -k * dz
            ax.plot(
                [-dia / 2, dia / 2], [z0, z0], color=c, lw=2, label=f"{lab} loop: D {dia:.0f}, H {h:.0f} mm"
            )
            ax.plot([-dia / 2, dia / 2], [z0 - h, z0 - h], color=c, lw=2)
            u = [i / 40 for i in range(41)]
            for sgn in (1.0, -1.0):  # half-turn helix seen from the side: x = r cos(pi u)
                ax.plot(
                    [sgn * dia / 2 * math.cos(math.pi * v) for v in u],
                    [z0 - h * v for v in u],
                    color=c,
                    lw=1,
                    ls="--",
                )
        ax.fill_between(
            [-mast_d_mm / 2, mast_d_mm / 2],
            60,
            -rows[0][3] - 120,
            color="k",
            alpha=0.2,
            label=f"mast {mast_d_mm:.0f} mm",
        )
        ax.legend(fontsize=8, loc="lower right")
        ax.set_xlabel("mm (side view; both loops drawn in one plane for dimensions, really 90° apart)")

    _drawing(draw, f"{name}: QFH side view", pk.files, "drawing")
    return pk


def vdipole_package(name: str, dp: dict[str, Any], freq_hz: float, results_dir: str) -> BuildPackage:
    pk = BuildPackage(name)
    arm = dp["arm_m"] * 1e3
    ang = dp["angle_deg"]
    gap = dp["gap_m"] * 1e3
    rod = 2 * dp["radius_m"] * 1e3
    shift = tuning_per_mm(freq_hz, 2 * arm)
    half = math.radians(ang / 2)
    e1 = (arm * math.sin(half), arm * math.cos(half))
    pk.files["dxf/bracket_template.dxf"] = dxf(
        [
            ("ARM", [(gap / 2, 0), (gap / 2 + e1[0], e1[1])], False),
            ("ARM", [(-gap / 2, 0), (-gap / 2 - e1[0], e1[1])], False),
        ]
    )
    pk.files["README.md"] = f"""# {name}: build package (SIMULATED design, NEC2; not yet built or measured)

Source design: `results/{results_dir}`. {TUBE_GAP_NOTE}

## Cut list
- Two arms of **{arm:.0f} mm**, each measured from the feed gap: {rod:.0f} mm aluminium rod or tube.
- Angle between the arms: **{ang:.0f}°**, horizontal, with a {gap:.0f} mm feed gap.
- Orientation: point the opening of the V north or south, so the null of the pattern falls
  east-west, where the near-polar orbits are least often seen.

## Feed
- Shield to one arm and centre to the other. Put a 1:1 current balun, or 4–6 clamp-on
  ferrites, at the feed point.
- Simulated Z_in is near 50 Ω, so no matching network is needed.

## NanoVNA tuning
- Sweep 124–151 MHz. The resonance moves about {shift:.2f} MHz per +1 mm of total arm length
  (both arms). Trim both arms equally: 1 mm off each arm raises the frequency by about
  {-2 * shift:.2f} MHz.
- The commonly quoted 53 cm arms resonate near 131 MHz in this model, because rod diameter
  and gap matter. Start long and trim.
"""
    pk.bom = [
        BomLine(f"{rod:.0f} mm aluminium rod, 1 m", "2", 8),
        BomLine("Terminal block / dipole centre bracket", "1", 5),
        BomLine("Coax + connector, 10 m; ferrite beads", "1", 25),
    ]
    pk.files["BOM.md"] = f"# {name}: bill of materials\n\n" + pk.bom_md()

    def draw(ax: Any) -> None:
        ax.plot([gap / 2, gap / 2 + e1[0]], [0, e1[1]], "b-", lw=3)
        ax.plot([-gap / 2, -gap / 2 - e1[0]], [0, e1[1]], "b-", lw=3)
        ax.plot([-gap / 2, gap / 2], [0, 0], "ro")
        ax.text(0, -30, f"arms {arm:.0f} mm, {ang:.0f}° apart, gap {gap:.0f} mm", ha="center", fontsize=9)
        ax.set_xlabel("mm (top view)")

    _drawing(draw, f"{name}: V-dipole, top view", pk.files, "drawing")
    return pk


def turnstile_package(
    name: str, dp: dict[str, Any], freq_hz: float, results_dir: str, vf: float = 0.66
) -> BuildPackage:
    pk = BuildPackage(name)
    arm = dp["arm_m"] * 1e3
    q = 299792458.0 / freq_hz / 4 * vf * 1e3
    pk.files["README.md"] = f"""# {name}: build package (SIMULATED design, NEC2; not yet built or measured)

Source design: `results/{results_dir}`. {TUBE_GAP_NOTE}

## Cut list
- Four arms of **{arm:.0f} mm**, drooping {dp["droop_deg"]:.0f}° below horizontal, crossed at 90°.
- Phasing: a 90° delay line is a quarter wave of coax, **{q:.0f} mm** for velocity factor
  {vf} (solid-PE RG-58/RG-59; check your cable's velocity factor). This replaces the ideal hybrid
  in the simulation.
- The simulated per-port impedance (about 60 + j32 Ω) is not 50 Ω, and the match is
  marginal (−10.7 dB). A 75 Ω quarter-wave phasing line is the classic fix. Simulate the
  real feed network before building; until then the QFH is the recommended VHF antenna.

## NanoVNA tuning
- Resonance moves about {tuning_per_mm(freq_hz, 2 * arm):.2f} MHz per +1 mm of total dipole length.
"""
    pk.bom = [
        BomLine("3 mm aluminium rod, 1 m", "4", 16),
        BomLine("Coax for the phasing line + feed, 10 m", "1", 20),
        BomLine("Centre hub (printed or PVC)", "1", 5),
    ]
    pk.files["BOM.md"] = f"# {name}: bill of materials\n\n" + pk.bom_md()

    def draw(ax: Any) -> None:
        c = math.cos(math.radians(dp["droop_deg"]))
        for ux, uy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            ax.plot([0, ux * arm * c], [0, uy * arm * c], "b-", lw=3)
        ax.text(
            0, -arm * c - 40, f"4 × {arm:.0f} mm arms, {dp['droop_deg']:.0f}° droop (top view)", ha="center"
        )

    _drawing(draw, f"{name}: turnstile", pk.files, "drawing")
    return pk


# ----------------------------------------------------------------------------- Ku-band (model only)
def dish_gain_dbi(d_m: float, f_hz: float, eff: float) -> float:
    """Parabolic reflector gain, eff × (π D / λ)²."""
    return 10 * math.log10(eff * (math.pi * d_m * f_hz / 299792458.0) ** 2)


def dish_hpbw_deg(d_m: float, f_hz: float, k: float = 70.0) -> float:
    """Half-power beamwidth ≈ k λ / D (degrees); k ≈ 70 for a typical edge taper."""
    return k * 299792458.0 / f_hz / d_m


def ku_package(name: str, cfg: dict[str, Any]) -> BuildPackage:
    p = cfg["params"]
    f = float(p["f_hz"])
    rows = []
    for d in p["dish_diameters_m"]:
        g = dish_gain_dbi(float(d), f, float(p["aperture_efficiency"]))
        bw = dish_hpbw_deg(float(d), f)
        rate = math.degrees(float(p["sat_speed_mps"]) / float(p["sat_altitude_m"]))
        rows.append(f"| {float(d):.2f} m | {g:.1f} dBi | {bw:.2f}° | {bw / rate:.1f} s |")
    pk = BuildPackage(name)
    pk.files["README.md"] = f"""# {name}: Ku-band receive options (MODEL ONLY, no custom build)

Brief Section 15: Starlink/OneWeb are a stretch goal. Ku-band antennas are bought, not built.
The numbers below are a simple reflector model (gain = η(πD/λ)², beamwidth ≈ 70λ/D). Parameters
come from `{cfg.get("_path", "")}` and are ASSUMPTIONS, not measurements.

## Dish options at {f / 1e9:.2f} GHz (aperture efficiency {p["aperture_efficiency"]})
| Dish | Gain | Half-power beamwidth | Time a satellite stays in the beam |
|---|---|---|---|
{chr(10).join(rows)}

The dwell time is for a satellite at {float(p["sat_altitude_m"]) / 1e3:.0f} km passing overhead
at {float(p["sat_speed_mps"]) / 1e3:.1f} km/s, as seen by a fixed dish pointed at zenith (worst case).

## What this means
- A fixed dish sees each LEO satellite for only seconds. Useful Doppler tracking needs either
  an az/el rotator driven from the TLE (as for the VHF/L-band passes), or the **bare LNB feed
  horn** pointed at zenith. A typical horn has about {p["horn_gain_dbi"]} dBi (ASSUMPTION) and a
  much wider beam, so you trade gain for visibility time.
- The LNB: a "universal" Ku LNB (9.75/10.6 GHz LO) converts 10.7–12.75 GHz down to
  950–2150 MHz, which an RTL-SDR (up to about 1.7 GHz) or a wider SDR can receive.
  - LNB LO drift is tens of kHz to MHz. Use a **PLL LNB with an external 25/27 MHz reference**
    if you want usable Doppler, otherwise the LO error swamps the satellite Doppler.
  - Power it through a bias-tee (13/18 V selects polarization, the 22 kHz tone selects the band).
- Starlink downlink signal structure and polarization: see brief Section 2 and the published
  research. **Verify before buying**; nothing here is measured.

## NanoVNA
Not applicable at Ku-band with a NanoVNA V1/H (up to 1.5–3 GHz). Check the LNB output with the SDR
instead (noise floor rises when the LNB is powered).
"""
    pk.bom = [
        BomLine("Universal Ku PLL LNB (single output)", "1", 25, "PLL type for LO stability"),
        BomLine("Offset dish 60 cm with mount (optional)", "1", 40),
        BomLine("Bias-tee 13/18 V + 22 kHz (or satellite finder supply)", "1", 15),
        BomLine(
            "Wideband SDR above 1.7 GHz (e.g. Airspy/HackRF class)",
            "1",
            200,
            "the RTL-SDR covers only part of the IF",
        ),
        BomLine("Az/el rotator for dish tracking (optional)", "1", 300, "only for the dish option"),
    ]
    pk.files["BOM.md"] = f"# {name}: bill of materials\n\n" + pk.bom_md()
    return pk
