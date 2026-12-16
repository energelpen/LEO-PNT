"""Single-feed, corner-truncated RHCP microstrip patch: analytic cavity / transmission-line model
(brief Section 15; Iridium 1616-1626.5 MHz, GNSS L1 as a variant).

Design equations (Balanis, *Antenna Theory*, 4th ed., ch. 14; Garg et al., *Microstrip Antenna
Design Handbook*, ch. 8 for the CP perturbation):

* width/length from the transmission-line model (fringing extension dL);
* quality factors: radiation Q_r = c sqrt(eps_eff) / (4 f h) (thin-substrate approximation),
  dielectric 1/tan d, conductor h sqrt(pi f mu0 sigma); radiation efficiency Q/Q_r;
* CP by mode splitting: two orthogonal modes at f0 (1 -+ 1/(2Q)) from a corner truncation of
  total area dS/S = 1/(2Q) (two corners of leg c: c = a / sqrt(2Q));
* feed on the mode diagonal: each mode is a parallel RLC, Z = sum R_m / (1 + j Q (f/f_m - f_m/f)),
  with R_m = R_edge cos^2(pi x / a) set to 50 ohm (then Z(f0) = 50 ohm);
* far field: each mode is a two-slot array over an **infinite** ground plane; the two modes are
  combined with the complex mode amplitudes, giving RHCP/LHCP gain and axial ratio vs
  elevation and frequency.

Limits: infinite ground plane (finite-ground back lobe and low-elevation roll-off are not
modelled), no surface waves, no probe inductance. These are the items the openEMS FDTD model
must check (PENDING: openEMS install approval).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from leo_pnt.antennas.patterns import FLOOR_DBI, AntennaPattern, cp_from_fields
from leo_pnt.core.constants import C

F64 = NDArray[np.float64]
MU0 = 4e-7 * math.pi
ETA0 = 376.730313668


@dataclass(frozen=True)
class Substrate:
    name: str
    eps_r: float
    tan_d: float
    h_m: float
    copper_sigma: float = 5.8e7
    source: str = ""


FR4 = Substrate(
    "FR-4", 4.4, 0.02, 1.6e-3, source="typical FR-4 datasheet values (eps_r 4.2-4.7); verify the board used"
)
RO4003C = Substrate(
    "RO4003C",
    3.38,
    0.0027,
    1.524e-3,
    source="Rogers RO4003C datasheet (process Dk 3.38, Df 0.0027 at 10 GHz)",
)


def eps_eff(eps_r: float, h: float, w: float) -> float:
    return (eps_r + 1) / 2 + (eps_r - 1) / 2 / math.sqrt(1 + 12 * h / w)


def fringe_dl(eps_e: float, h: float, w: float) -> float:
    return 0.412 * h * (eps_e + 0.3) * (w / h + 0.264) / ((eps_e - 0.258) * (w / h + 0.8))


def resonant_freq(a: float, sub: Substrate) -> float:
    """TM10 resonance of a square patch of side ``a`` (transmission-line model)."""
    e = eps_eff(sub.eps_r, sub.h_m, a)
    return C / (2 * math.sqrt(e) * (a + 2 * fringe_dl(e, sub.h_m, a)))


@dataclass(frozen=True)
class PatchDesign:
    freq_hz: float
    sub: Substrate
    side_m: float
    trunc_m: float  # leg of each truncated corner triangle
    feed_from_edge_m: float  # probe distance from the edge along each mode axis
    q_total: float
    q_rad: float
    eff_rad: float
    f_low_hz: float
    f_high_hz: float
    r_edge_ohm: float
    sense: str = "RHCP"

    def z_in(self, f: F64) -> NDArray[np.complex128]:
        r_m = self.r_edge_ohm * math.cos(math.pi * self.feed_from_edge_m / self.side_m) ** 2
        z = np.zeros_like(np.asarray(f, dtype=np.float64), dtype=np.complex128)
        for fm in (self.f_low_hz, self.f_high_hz):
            z += r_m / (1 + 1j * self.q_total * (f / fm - fm / f))
        return z

    def s11_db(self, f: F64, z0: float = 50.0) -> F64:
        z = self.z_in(f)
        out: F64 = 20 * np.log10(np.abs((z - z0) / (z + z0)))
        return out

    def mode_amplitudes(self, f: float) -> tuple[complex, complex]:
        """(x-mode, y-mode) amplitudes; for RHCP the x-mode is the higher-frequency one."""
        a_lo = 1 / (1 + 1j * self.q_total * (f / self.f_low_hz - self.f_low_hz / f))
        a_hi = 1 / (1 + 1j * self.q_total * (f / self.f_high_hz - self.f_high_hz / f))
        return (a_hi, a_lo) if self.sense == "RHCP" else (a_lo, a_hi)

    def fields(self, theta: F64, phi: F64, f: float) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Far-field E_theta, E_phi (arbitrary scale) over an infinite ground plane."""
        k0 = 2 * math.pi * f / C
        a = self.side_m
        st, ct = np.sin(theta), np.cos(theta)
        ax, ay = self.mode_amplitudes(f)

        def slot_pair(u: F64, v: F64) -> F64:
            # mode with radiating edges normal to u: sinc across the edge length, cos array factor
            x = k0 * a / 2 * st * v
            sinc = np.where(np.abs(x) < 1e-9, 1.0, np.sin(x) / np.where(np.abs(x) < 1e-9, 1.0, x))
            out: F64 = sinc * np.cos(k0 * a / 2 * st * u)
            return out

        fx = slot_pair(np.cos(phi), np.sin(phi))
        fy = slot_pair(np.sin(phi), np.cos(phi))
        e_th = ax * fx * np.cos(phi) + ay * fy * np.sin(phi)
        e_ph = -ax * fx * ct * np.sin(phi) + ay * fy * ct * np.cos(phi)
        return np.asarray(e_th, dtype=np.complex128), np.asarray(e_ph, dtype=np.complex128)

    def pattern(self, f: float | None = None, el_step: float = 2.0, az_step: float = 5.0) -> AntennaPattern:
        f = self.freq_hz if f is None else f
        el = np.arange(0.0, 90.0 + 1e-9, el_step)
        az = np.arange(0.0, 360.0 + 1e-9, az_step)
        ee, aa = np.meshgrid(el, az, indexing="ij")
        theta = np.radians(90.0 - ee)
        phi = np.radians(np.mod(90.0 - aa, 360.0))  # compass az -> math angle from east
        eth, eph = self.fields(theta, phi, f)
        p = np.abs(eth) ** 2 + np.abs(eph) ** 2
        # directivity: integrate over the upper hemisphere on a fine grid
        th_g = np.radians(np.linspace(0, 90, 181))
        ph_g = np.radians(np.linspace(0, 360, 361))
        tg, pg = np.meshgrid(th_g, ph_g, indexing="ij")
        e1, e2 = self.fields(tg, pg, f)
        pint = np.trapezoid(
            np.trapezoid((np.abs(e1) ** 2 + np.abs(e2) ** 2) * np.sin(tg), ph_g, axis=1), th_g
        )
        d = 4 * math.pi * p / pint
        z = complex(self.z_in(np.array([f]))[0])
        mm = -10 * math.log10(1 - abs((z - 50) / (z + 50)) ** 2)
        g = d * self.eff_rad
        fr, fl = cp_from_fields(eth, eph)
        with np.errstate(divide="ignore"):
            g_r = np.maximum(10 * np.log10(np.maximum(g * fr, 1e-30)) - mm, FLOOR_DBI)
            g_l = np.maximum(10 * np.log10(np.maximum(g * fl, 1e-30)) - mm, FLOOR_DBI)
        meta = {
            "tool": "analytic cavity model (infinite ground)",
            "substrate": self.sub.name,
            "side_m": self.side_m,
            "trunc_m": self.trunc_m,
            "eff_rad": self.eff_rad,
            "mismatch_loss_db": mm,
        }
        return AntennaPattern(f"patch_{self.sub.name}", f, el, az, g_r, g_l, meta)

    def axial_ratio_broadside_db(self, f: F64) -> F64:
        out = []
        for fk in np.atleast_1d(f):
            ax, ay = self.mode_amplitudes(float(fk))
            er, el = abs(ax + 1j * ay), abs(ax - 1j * ay)
            out.append(20 * math.log10((er + el) / max(abs(er - el), 1e-12)))
        return np.asarray(out)


def design_patch(freq_hz: float, sub: Substrate = FR4, sense: str = "RHCP") -> PatchDesign:
    """Square corner-truncated patch for CP at ``freq_hz`` (centre between the two modes)."""
    from scipy.optimize import brentq

    a = brentq(lambda s: resonant_freq(s, sub) - freq_hz, 0.1 * C / freq_hz, 0.7 * C / freq_hz)
    e = eps_eff(sub.eps_r, sub.h_m, a)
    q_rad = C * math.sqrt(e) / (4 * freq_hz * sub.h_m)
    q_d = 1 / sub.tan_d
    q_c = sub.h_m * math.sqrt(math.pi * freq_hz * MU0 * sub.copper_sigma)
    q = 1 / (1 / q_rad + 1 / q_d + 1 / q_c)
    eff = q / q_rad
    lam = C / freq_hz
    k0h = 2 * math.pi / lam * sub.h_m
    g1 = a / (120 * lam) * (1 - k0h**2 / 24)
    r_edge = 1 / (2 * g1)
    # feed position where R_edge cos^2(pi x/a) = 50
    x = a / math.pi * math.acos(math.sqrt(min(1.0, 50.0 / r_edge)))
    trunc = a / math.sqrt(2 * q)
    return PatchDesign(
        freq_hz,
        sub,
        a,
        trunc,
        x,
        q,
        q_rad,
        eff,
        freq_hz * (1 - 1 / (2 * q)),
        freq_hz * (1 + 1 / (2 * q)),
        r_edge,
        sense.upper(),
    )


def sensitivity(design: PatchDesign, d_side_m: float = 1e-3, d_eps: float = 0.2) -> dict[str, float]:
    """Centre-frequency shift for build errors: side +-d_side, substrate eps_r +-d_eps."""
    f0 = resonant_freq(design.side_m, design.sub)
    f_side = resonant_freq(design.side_m + d_side_m, design.sub)
    sub2 = Substrate(design.sub.name, design.sub.eps_r + d_eps, design.sub.tan_d, design.sub.h_m)
    f_eps = resonant_freq(design.side_m, sub2)
    f = np.linspace(design.freq_hz * 0.9, design.freq_hz * 1.1, 4001)
    ok = f[design.axial_ratio_broadside_db(f) <= 3.0]
    bw_ar = float(np.max(ok) - np.min(ok)) if ok.size else 0.0
    s11 = design.s11_db(f)
    ok2 = f[s11 <= -10.0]
    bw_s11 = float(np.max(ok2) - np.min(ok2)) if ok2.size else 0.0
    return {
        "s11_10db_bandwidth_hz": bw_s11,
        "df_per_side_mm_hz": f_side - f0,
        "df_per_eps_0p2_hz": f_eps - f0,
        "ar3db_bandwidth_hz": bw_ar,
    }
