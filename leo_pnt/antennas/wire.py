"""Wire antennas by method of moments (NEC2 via PyNEC, GPL-3, used as a library): V-dipole,
turnstile (crossed dipoles in quadrature) and quadrifilar helix (QFH), brief Section 15.

Geometry is code: each builder returns a :class:`WireModel` (wires + feeds) in metres, antenna
base at height ``height_m`` above the ground plane z = 0, x = east, y = north. :func:`simulate`
runs a frequency sweep (impedance, S11) and a pattern at the design frequency over a free-space,
perfect or lossy ("rooftop": concrete-like, assumed eps_r/sigma) ground, and returns
:class:`WireResult` with an :class:`~leo_pnt.antennas.patterns.AntennaPattern` (RHCP/LHCP).
Efficiency is computed from a separate free-space full-sphere run (wire conductor loss only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.antennas.patterns import FLOOR_DBI, AntennaPattern, cp_from_fields
from leo_pnt.core.constants import C

F64 = NDArray[np.float64]
Vec = tuple[float, float, float]


@dataclass
class Wire:
    p1: Vec
    p2: Vec
    segments: int
    radius_m: float


@dataclass
class Feed:
    wire_index: int  # index into WireModel.wires
    segment: int  # 1-based segment on that wire
    voltage: complex = 1.0


@dataclass
class WireModel:
    name: str
    wires: list[Wire]
    feeds: list[Feed]
    params: dict[str, Any] = field(default_factory=dict)

    def total_length_m(self) -> float:
        return float(sum(math.dist(w.p1, w.p2) for w in self.wires))


@dataclass(frozen=True)
class Ground:
    kind: str = "free"  # free | perfect | real
    eps_r: float = 5.0
    sigma_s_m: float = 0.01

    def describe(self) -> str:
        return self.kind if self.kind != "real" else f"real(eps_r={self.eps_r}, sigma={self.sigma_s_m} S/m)"


def _segs(length: float, freq_hz: float, per_lambda: int = 40, minimum: int = 1) -> int:
    return max(minimum, math.ceil(length / (C / freq_hz) * per_lambda))


# ---- builders ------------------------------------------------------------------------------
def v_dipole(
    freq_hz: float,
    arm_m: float,
    angle_deg: float = 120.0,
    radius_m: float = 1.5e-3,
    gap_m: float = 0.04,
    height_m: float = 1.5,
    bearing_deg: float = 0.0,
) -> WireModel:
    """Horizontal V: two arms with ``angle_deg`` between them, bisector at ``bearing_deg`` from north."""
    half = math.radians(angle_deg / 2)
    b = math.radians(bearing_deg)
    bis = (math.sin(b), math.cos(b))
    perp = (math.cos(b), -math.sin(b))
    f1 = (perp[0] * gap_m / 2, perp[1] * gap_m / 2, height_m)
    f2 = (-perp[0] * gap_m / 2, -perp[1] * gap_m / 2, height_m)
    u1 = (
        bis[0] * math.cos(half) + perp[0] * math.sin(half),
        bis[1] * math.cos(half) + perp[1] * math.sin(half),
    )
    u2 = (
        bis[0] * math.cos(half) - perp[0] * math.sin(half),
        bis[1] * math.cos(half) - perp[1] * math.sin(half),
    )
    e1 = (f1[0] + arm_m * u1[0], f1[1] + arm_m * u1[1], height_m)
    e2 = (f2[0] + arm_m * u2[0], f2[1] + arm_m * u2[1], height_m)
    n = _segs(arm_m, freq_hz, minimum=11)
    wires = [Wire(f2, f1, 1, radius_m), Wire(f1, e1, n, radius_m), Wire(f2, e2, n, radius_m)]
    return WireModel(
        "v_dipole",
        wires,
        [Feed(0, 1)],
        {"arm_m": arm_m, "angle_deg": angle_deg, "radius_m": radius_m, "gap_m": gap_m, "height_m": height_m},
    )


def turnstile(
    freq_hz: float,
    arm_m: float,
    droop_deg: float = 30.0,
    radius_m: float = 1.5e-3,
    gap_m: float = 0.04,
    height_m: float = 1.5,
    sense: str = "RHCP",
) -> WireModel:
    """Two crossed drooping dipoles fed with equal amplitude and +-90 deg phase (ideal hybrid)."""
    d = math.radians(droop_deg)
    wires: list[Wire] = []
    feeds: list[Feed] = []
    z_off = (0.0, 0.03)  # separate the two feed points vertically (no crossing wires)
    phase = -1j if sense.upper() == "RHCP" else 1j  # sign checked by simulation (tests)
    for k, (ux, uy) in enumerate(((1.0, 0.0), (0.0, 1.0))):
        z = height_m + z_off[k]
        f1 = (ux * gap_m / 2, uy * gap_m / 2, z)
        f2 = (-ux * gap_m / 2, -uy * gap_m / 2, z)
        dx, dz = math.cos(d), -math.sin(d)
        e1 = (f1[0] + arm_m * dx * ux, f1[1] + arm_m * dx * uy, z + arm_m * dz)
        e2 = (f2[0] - arm_m * dx * ux, f2[1] - arm_m * dx * uy, z + arm_m * dz)
        n = _segs(arm_m, freq_hz, minimum=11)
        i0 = len(wires)
        wires += [Wire(f2, f1, 1, radius_m), Wire(f1, e1, n, radius_m), Wire(f2, e2, n, radius_m)]
        feeds.append(Feed(i0, 1, 1.0 if k == 0 else phase))
    return WireModel(
        "turnstile", wires, feeds, {"arm_m": arm_m, "droop_deg": droop_deg, "height_m": height_m}
    )


def _helix_side(
    p_top: Vec, ang0: float, r: float, z_top: float, z_bot: float, twist: float, n_pts: int
) -> list[Vec]:
    pts = []
    for i in range(n_pts + 1):
        s = i / n_pts
        a = ang0 + twist * math.pi * s
        pts.append((r * math.cos(a), r * math.sin(a), z_top + (z_bot - z_top) * s))
    pts[0] = p_top
    return pts


def qfh(
    freq_hz: float,
    loop_large_m: float,
    loop_small_m: float,
    d_over_h: float = 0.44,
    radius_m: float = 3.0e-3,
    height_m: float = 1.5,
    sense: str = "RHCP",
    feed_dz_m: float = 0.015,
    n_pts: int = 16,
) -> WireModel:
    """Self-phased QFH: two bifilar loops (half-turn helices) rotated 90 deg, fed in parallel at the
    top. ``loop_*_m`` are total loop lengths (2 D + 2 sqrt(H^2 + (pi D / 2)^2)).

    Winding: the base geometry (helices clockwise going down seen from above, small loop at
    +90 deg from the large one) radiates **LHCP** towards the zenith in NEC2 (checked in the
    tests against an axial-mode helix); ``sense="RHCP"`` returns its mirror image (y -> -y),
    i.e. counter-clockwise helices with the small loop at -90 deg."""
    twist = -1
    wires: list[Wire] = []
    feeds: list[Feed] = []
    dims = {}

    def solve(length: float) -> tuple[float, float]:
        # length = 2 D + 2 sqrt(H^2 + (pi D/2)^2), D = k H
        k = d_over_h
        h = length / (2 * k + 2 * math.sqrt(1 + (math.pi * k / 2) ** 2))
        return k * h, h

    _d_l, h_l = solve(loop_large_m)
    z_top = height_m + h_l
    for idx, (length, ang0) in enumerate(((loop_large_m, 0.0), (loop_small_m, math.pi / 2))):
        dia, h = solve(length)
        r = dia / 2
        zt = z_top - idx * feed_dz_m
        zb = zt - h
        a = (r * math.cos(ang0), r * math.sin(ang0), zt)
        b = (-a[0], -a[1], zt)
        n_rad = _segs(dia, freq_hz, minimum=5) | 1
        i_top = len(wires)
        wires.append(Wire(b, a, n_rad, radius_m))
        feeds.append(Feed(i_top, (n_rad + 1) // 2))
        ends = []
        for p_top, a0 in ((a, ang0), (b, ang0 + math.pi)):
            pts = _helix_side(p_top, a0, r, zt, zb, twist, n_pts)
            seg_len = math.dist(pts[0], pts[1])
            ns = _segs(seg_len, freq_hz, minimum=1)
            wires += [Wire(pts[i], pts[i + 1], ns, radius_m) for i in range(n_pts)]
            ends.append(pts[-1])
        wires.append(Wire(ends[0], ends[1], n_rad, radius_m))
        dims[f"loop{idx}"] = {"length_m": length, "diameter_m": dia, "height_m": h}
    if sense.upper() == "RHCP":
        wires = [
            Wire((w.p1[0], -w.p1[1], w.p1[2]), (w.p2[0], -w.p2[1], w.p2[2]), w.segments, w.radius_m)
            for w in wires
        ]
    elif sense.upper() != "LHCP":
        raise ValueError(sense)
    return WireModel(
        "qfh",
        wires,
        feeds,
        {
            "loop_large_m": loop_large_m,
            "loop_small_m": loop_small_m,
            "d_over_h": d_over_h,
            "radius_m": radius_m,
            "height_m": height_m,
            "sense": sense.upper(),
            "dims": dims,
            "top_z_m": z_top,
        },
    )


# ---- NEC run ------------------------------------------------------------------------------
@dataclass
class WireResult:
    model: WireModel
    ground: Ground
    freqs_hz: F64
    z_in: NDArray[np.complex128]
    pattern: AntennaPattern
    efficiency: float
    z0: float = 50.0

    @property
    def s11_db(self) -> F64:
        g = (self.z_in - self.z0) / (self.z_in + self.z0)
        out: F64 = 20 * np.log10(np.abs(g))
        return out

    @property
    def vswr(self) -> F64:
        g = np.abs((self.z_in - self.z0) / (self.z_in + self.z0))
        out: F64 = (1 + g) / (1 - g)
        return out

    def bandwidth_hz(self, s11_db: float = -10.0) -> float:
        ok = self.s11_db <= s11_db
        if not np.any(ok):
            return 0.0
        f = self.freqs_hz[ok]
        return float(np.max(f) - np.min(f))

    def mismatch_loss_db(self, freq_hz: float) -> float:
        s = np.interp(freq_hz, self.freqs_hz, self.s11_db)
        return float(-10 * np.log10(1 - 10 ** (s / 10)))


def _context(model: WireModel, ground: Ground, conductivity: float | None) -> Any:
    from PyNEC import nec_context

    ctx = nec_context()
    ctx.set_extended_thin_wire_kernel(True)
    geo = ctx.get_geometry()
    for i, w in enumerate(model.wires):
        geo.wire(i + 1, w.segments, *w.p1, *w.p2, w.radius_m, 1.0, 1.0)
    ctx.geometry_complete(1 if ground.kind != "free" else 0)
    if conductivity:
        ctx.ld_card(5, 0, 0, 0, conductivity, 0.0, 0.0)
    if ground.kind == "perfect":
        ctx.gn_card(1, 0, 0, 0, 0, 0, 0, 0)
    elif ground.kind == "real":
        ctx.gn_card(2, 0, ground.eps_r, ground.sigma_s_m, 0, 0, 0, 0)
    elif ground.kind != "free":
        raise ValueError(ground.kind)
    for fd in model.feeds:
        ctx.ex_card(0, fd.wire_index + 1, fd.segment, 0, fd.voltage.real, fd.voltage.imag, 0, 0, 0, 0)
    return ctx


def _z_in(ctx: Any, model: WireModel, idx: int) -> complex:
    """Input impedance seen by a parallel feed: V / sum of feed currents."""
    ai = ctx.get_input_parameters(idx)
    cur = np.atleast_1d(ai.get_current())
    v = np.atleast_1d(ai.get_voltage())
    if len(model.feeds) == 1:
        return complex(v[0] / cur[0])
    if all(f.voltage == model.feeds[0].voltage for f in model.feeds):
        return complex(v[0] / np.sum(cur))
    # quadrature-fed (turnstile): report the impedance of each port; use the first for S11
    return complex(v[0] / cur[0])


def simulate(
    model: WireModel,
    freq_hz: float,
    ground: Ground = Ground(),
    sweep: tuple[float, float, int] | None = None,
    el_step_deg: float = 2.0,
    az_step_deg: float = 5.0,
    conductivity_s_m: float | None = 3.5e7,  # aluminium
) -> WireResult:
    f_lo, f_hi, n = sweep or (freq_hz * 0.9, freq_hz * 1.1, 41)
    freqs = np.linspace(f_lo, f_hi, n)
    ctx = _context(model, ground, conductivity_s_m)
    ctx.fr_card(0, n, f_lo / 1e6, (freqs[1] - freqs[0]) / 1e6 if n > 1 else 0.0)
    ctx.xq_card(0)
    z = np.array([_z_in(ctx, model, i) for i in range(n)])

    # pattern at the design frequency (theta from zenith, phi counter-clockwise from x = east)
    ctx = _context(model, ground, conductivity_s_m)
    ctx.fr_card(0, 1, freq_hz / 1e6, 0.0)
    th_max = 90.0 if ground.kind != "free" else 180.0
    n_th = round(th_max / el_step_deg) + 1
    n_ph = round(360.0 / az_step_deg) + 1
    ctx.rp_card(0, n_th, n_ph, 0, 5, 0, 0, 0.0, 0.0, el_step_deg, az_step_deg, 0.0, 0.0)
    rp = ctx.get_radiation_pattern(0)
    g_tot = np.asarray(rp.get_gain(), dtype=np.float64).reshape(n_th, n_ph)
    eth = np.asarray(rp.get_e_theta(), dtype=np.complex128).reshape(n_th, n_ph)
    eph = np.asarray(rp.get_e_phi(), dtype=np.complex128).reshape(n_th, n_ph)
    fr, fl = cp_from_fields(eth, eph)
    with np.errstate(divide="ignore"):
        g_r = np.maximum(g_tot + 10 * np.log10(np.maximum(fr, 1e-30)), FLOOR_DBI)
        g_l = np.maximum(g_tot + 10 * np.log10(np.maximum(fl, 1e-30)), FLOOR_DBI)
    theta = np.arange(n_th) * el_step_deg
    phi = np.arange(n_ph) * az_step_deg
    el = 90.0 - theta  # descending -> flip to ascending
    az_nec = np.mod(90.0 - phi, 360.0)  # compass azimuth of each phi column
    order = np.argsort(az_nec[:-1])
    az = np.append(az_nec[:-1][order], 360.0)
    cols = np.append(order, order[0])
    g_r = g_r[::-1][:, cols]
    g_l = g_l[::-1][:, cols]
    el_asc: F64 = np.asarray(el[::-1], dtype=np.float64)
    # realised gain: subtract the mismatch loss at the design frequency
    gm = (z - 50.0) / (z + 50.0)
    mm = -10 * np.log10(1 - np.interp(freq_hz, freqs, np.abs(gm) ** 2))
    pat = AntennaPattern(
        model.name,
        freq_hz,
        el_asc,
        az,
        g_r - mm,
        g_l - mm,
        {
            "ground": ground.describe(),
            "params": model.params,
            "mismatch_loss_db": float(mm),
            "tool": "NEC2 (PyNEC)",
        },
    )
    eff = efficiency(model, freq_hz, conductivity_s_m)
    return WireResult(model, ground, freqs, z, pat, eff)


def efficiency(model: WireModel, freq_hz: float, conductivity_s_m: float | None) -> float:
    """Radiation efficiency in free space: (1/4pi) * integral of directive gain over the sphere."""
    ctx = _context(model, Ground("free"), conductivity_s_m)
    ctx.fr_card(0, 1, freq_hz / 1e6, 0.0)
    step = 5.0
    n_th, n_ph = 37, 73
    ctx.rp_card(0, n_th, n_ph, 0, 5, 0, 0, 0.0, 0.0, step, step, 0.0, 0.0)
    g = 10 ** (np.asarray(ctx.get_radiation_pattern(0).get_gain(), dtype=np.float64).reshape(n_th, n_ph) / 10)
    th = np.radians(np.arange(n_th) * step)
    w_th = np.sin(th) * np.radians(step)
    w_th[[0, -1]] *= 0.5
    w_ph = np.full(n_ph, np.radians(step))
    w_ph[[0, -1]] *= 0.5
    return float(np.sum(g * w_th[:, None] * w_ph[None, :]) / (4 * math.pi))


def wavelength(freq_hz: float) -> float:
    return C / freq_hz


def quick_eval(
    model: WireModel, freq_hz: float, conductivity_s_m: float | None = 3.5e7
) -> tuple[complex, float, float]:
    """Free-space input impedance and zenith RHCP/LHCP gain [dBi] at one frequency (for tuning)."""
    ctx = _context(model, Ground("free"), conductivity_s_m)
    ctx.fr_card(0, 1, freq_hz / 1e6, 0.0)
    ctx.rp_card(0, 1, 1, 0, 5, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    rp = ctx.get_radiation_pattern(0)
    z = _z_in(ctx, model, 0)
    g = float(np.asarray(rp.get_gain()).ravel()[0])
    fr, fl = cp_from_fields(np.asarray(rp.get_e_theta()).ravel(), np.asarray(rp.get_e_phi()).ravel())
    return z, g + 10 * math.log10(max(float(fr[0]), 1e-30)), g + 10 * math.log10(max(float(fl[0]), 1e-30))


def design_v_dipole(freq_hz: float, angle_deg: float = 120.0, **kw: Any) -> WireModel:
    """Arm length minimising |S11| (50 ohm) at ``freq_hz`` (free space; the ground check is separate)."""
    from scipy.optimize import minimize_scalar

    lam = C / freq_hz

    def cost(arm: float) -> float:
        z, _, _ = quick_eval(v_dipole(freq_hz, arm, angle_deg, **kw), freq_hz)
        return float(abs((z - 50) / (z + 50)))

    r = minimize_scalar(cost, bounds=(0.18 * lam, 0.3 * lam), method="bounded", options={"xatol": 1e-4})
    return v_dipole(freq_hz, float(r.x), angle_deg, **kw)


def design_qfh(freq_hz: float, sense: Any = "RHCP", **kw: Any) -> WireModel:
    """Loop lengths (mean scale s and split k: L = lambda s (1 +- k)) minimising
    |S11|^2 + (LHCP/RHCP field ratio at zenith)^2, i.e. match and circularity together."""
    from scipy.optimize import minimize

    lam = C / freq_hz

    def build(x: F64) -> WireModel:
        s, k = float(x[0]), float(x[1])
        return qfh(freq_hz, lam * s * (1 + k), lam * s * (1 - k), sense=sense, **kw)

    def cost(x: F64) -> float:
        z, gr, gl = quick_eval(build(x), freq_hz)
        co, cx = (gr, gl) if sense.upper() == "RHCP" else (gl, gr)
        return float(abs((z - 50) / (z + 50)) ** 2 + 10 ** ((cx - co) / 10))

    r = minimize(cost, np.array([1.02, 0.04]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
    m = build(r.x)
    m.params["design_cost"] = float(r.fun)
    return m
