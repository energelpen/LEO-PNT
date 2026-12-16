"""EKF v1 and RTS smoother (brief Sections 9 and 12, Week 5).

State (named blocks, :class:`~leo_pnt.estimation.models.StateLayout`):

* ``pos`` (3) and ``vel`` (3): receiver ECEF [m, m/s]. Motion model ``static`` (velocity
  fixed at zero, a tiny position random walk) or ``cv`` (constant velocity, white acceleration
  with PSD ``q_acc`` [m^2/s^3] per axis);
* ``drift:<frontend>`` (1): ``D = c * (clock drift + LO offset)`` [m/s] with random-walk PSD
  from the oscillator's Allan parameters (``q_D = c^2 * 2 pi^2 h_-2``) plus white-FM noise
  folded into the measurement (``h0``);
* ``bias:<frontend>:<system>`` (1, only with pseudoranges): ``B`` [m], ``dB/dt = D``;
* ``df:<sat>`` (1 per satellite): ``S = c * dtdot_s`` [m/s], a random walk with PSD ``q_sat``;
* v2 (Week 6), optional: ``orb:<sat>`` (6): RIC orbit error ``[dr, dv]`` relative to the TLE orbit,
  Clohessy-Wiltshire dynamics and a TLE-age prior (:mod:`leo_pnt.orbits.orbit_error`);
  ``iono_scale`` (1): relative error ``k`` of the ionosphere model, ``I = (1 + k) I_model``,
  first-order Gauss-Markov (:mod:`leo_pnt.channel.ionosphere`). A per-satellite constant STEC
  offset is unobservable from Doppler (only dI/dt enters), so the residual is a model scale.

Measurements use the same models and analytic Jacobians as the batch solver
(:func:`~leo_pnt.estimation.models.predict`). Each epoch is a vector update; every row first
passes a NIS gate (chi-square 1 dof, ``gate_p``). The epoch NIS of the accepted rows is stored
for the consistency test. The Joseph form keeps P symmetric positive definite.
:func:`rts_smooth` is the Rauch-Tung-Striebel smoother over the stored filter history.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2

from leo_pnt.channel.ionosphere import IonoModel
from leo_pnt.core.constants import C
from leo_pnt.estimation.integrity import ekf_hpl, innovation_fde
from leo_pnt.estimation.models import K_DOP, K_PR, K_PRR, StateLayout, predict
from leo_pnt.orbits.orbit_error import TleAgeErrorModel, cw_stm, ecef_maps, ric_basis
from leo_pnt.sim.clocks import OscillatorProfile
from leo_pnt.sim.measurement_sim import ObservationBatch

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class EKFConfig:
    motion: str = "static"  # static | cv | orbit (ECEF two-body + J2, for a receiver in orbit)
    q_acc: float = 1e-4  # [m^2/s^3] per axis for cv
    q_pos_static: float = 1e-10  # [m^2/s] tiny random walk that keeps P well conditioned
    oscillator: OscillatorProfile | None = None
    q_drift: float | None = None  # overrides the oscillator [m^2/s^3]
    q_sat: float = (C * 1e-11) ** 2  # sat-offset random walk [m^2/s^3]
    init_pos_sigma_m: float = 10e3
    init_vel_sigma_mps: float = 0.01
    init_drift_sigma_mps: float = C * 0.5e-6
    init_sat_sigma_mps: float = C * 1e-6
    init_bias_sigma_m: float = 1e5
    gate_p: float = 0.999  # per-row NIS gate probability (0 or 1 disables)
    light_time: bool = True
    # v2
    orbit_model: TleAgeErrorModel | None = None  # prior/process noise of orb:<sat> states
    tle_age_days: float = 1.0
    iono: IonoModel | None = None  # apply this model's delay/rate (None: no iono term)
    iono_scale_sigma: float = 0.3  # prior sigma of the iono_scale state (if in the layout)
    iono_scale_tau_s: float = 3600.0
    # integrity (Week 8): innovation FDE and protection levels (0 disables)
    fde_p_fa: float = 0.0
    fde_max_exclusions: int = 2
    pl_p_md: float = 1e-3
    pl_p_ff: float = 1e-7
    # GNSS/LEO consistency (Week 10, brief Section 16.3): a windowed joint NIS of the rows that
    # are *not* on ``consistency_frontend`` (the LEO rows) tests whether the state, which GNSS
    # dominates, still agrees with LEO. On alarm the rows of that front end are dropped for the
    # rest of the run (spoofing / GNSS fault response). None disables.
    consistency_frontend: str | None = None
    consistency_window: int = 30  # epochs
    consistency_p_fa: float = 1e-3  # per test (one test per epoch once the window is full)


def mean_motions(batch: ObservationBatch, sat_pos: F64, sat_vel: F64) -> dict[str, float]:
    """Mean motion [rad/s] of each satellite at its first row (for the CW orbit-error dynamics)."""
    _, n = ric_basis(sat_pos, sat_vel)
    out: dict[str, float] = {}
    for j, sid in enumerate(batch.sat_ids):
        rows = np.flatnonzero(batch.sat == j)
        if rows.size:
            out[sid] = float(n[rows[0]])
    return out


def ekf_layout(
    batch: ObservationBatch,
    sat_freq_constellations: set[str] | None = None,
    orbit_constellations: set[str] | None = None,
    iono_scale: bool = False,
) -> StateLayout:
    """Filter layout; ``df:<sat>`` only for constellations in ``sat_freq_constellations`` (all if None)."""
    lay = StateLayout()
    lay.add("pos", 3)
    lay.add("vel", 3)
    for fe in sorted(set(batch.frontend.tolist())):
        lay.add(f"drift:{batch.frontends[fe]}", 1)
    pr = batch.kind == K_PR
    for fe in sorted(set(batch.frontend[pr].tolist())):
        for sysname in sorted(
            {batch.constellations[s] for s in batch.sat[pr & (batch.frontend == fe)].tolist()}
        ):
            lay.add(f"bias:{batch.frontends[fe]}:{sysname}", 1)
    dop = ~pr
    for s in sorted(set(batch.sat[dop].tolist())):
        if sat_freq_constellations is not None and batch.constellations[s] not in sat_freq_constellations:
            continue
        lay.add(f"df:{batch.sat_ids[s]}", 1)
    for s in sorted(set(batch.sat.tolist())):
        if orbit_constellations and batch.constellations[s] in orbit_constellations:
            lay.add(f"orb:{batch.sat_ids[s]}", 6)
    if iono_scale:
        lay.add("iono_scale", 1)
    return lay


@dataclass
class FilterHistory:
    t_s: list[float] = field(default_factory=list)
    x_pred: list[F64] = field(default_factory=list)
    p_pred: list[F64] = field(default_factory=list)
    x_upd: list[F64] = field(default_factory=list)
    p_upd: list[F64] = field(default_factory=list)
    f: list[F64] = field(default_factory=list)  # transition into this epoch
    nis: list[float] = field(default_factory=list)
    n_used: list[int] = field(default_factory=list)
    n_rejected: list[int] = field(default_factory=list)
    hpl_m: list[float] = field(default_factory=list)  # horizontal protection level (FDE runs)
    excluded: list[list[str]] = field(default_factory=list)  # satellites excluded by FDE
    alarm: list[bool] = field(default_factory=list)  # GNSS/LEO consistency alarm raised (latched)


@dataclass
class EKFResult:
    layout: StateLayout
    history: FilterHistory
    x: F64
    P: F64

    def arrays(self, which: str = "upd") -> tuple[F64, F64, F64]:
        xs = np.array(self.history.x_upd if which == "upd" else self.history.x_pred)
        ps = np.array(self.history.p_upd if which == "upd" else self.history.p_pred)
        return np.array(self.history.t_s), xs, ps


class EKF:
    def __init__(
        self,
        layout: StateLayout,
        cfg: EKFConfig,
        x0: F64,
        p0: F64 | None = None,
        n_sat: dict[str, float] | None = None,
        utc0_h: float = 0.0,
        enu_rot: F64 | None = None,
    ) -> None:
        self.lay = layout
        self.enu_rot = enu_rot  # ECEF -> ENU rotation at the site (protection levels)
        self._last_hpl = math.nan
        self._last_excluded: list[str] = []
        self.cfg = cfg
        self.x = np.array(x0, dtype=np.float64)
        self.n_sat: dict[str, float] = dict(n_sat or {})  # mean motion per satellite (CW dynamics)
        self.utc0_h = utc0_h  # UTC hour of day at t = 0 (ionosphere local time)
        self.P = p0 if p0 is not None else self.initial_covariance()
        self.hist = FilterHistory()
        self.t: float | None = None
        self._cons: list[tuple[float, int]] = []  # (joint NIS, dof) of the reference rows per epoch
        self.alarm = False
        self.alarm_t: float | None = None

    def initial_covariance(self) -> F64:
        c = self.cfg
        d = np.zeros(self.lay.size)
        for name, sl in self.lay.blocks.items():
            if name == "pos":
                d[sl] = c.init_pos_sigma_m**2
            elif name == "vel":
                d[sl] = (c.init_vel_sigma_mps if c.motion in ("cv", "orbit") else 1e-6) ** 2
            elif name.startswith("drift:"):
                d[sl] = c.init_drift_sigma_mps**2
            elif name.startswith("df:"):
                d[sl] = c.init_sat_sigma_mps**2
            elif name.startswith("bias:"):
                d[sl] = c.init_bias_sigma_m**2
            elif name == "iono_scale":
                d[sl] = c.iono_scale_sigma**2
        p = np.diag(d)
        for name, sl in self.lay.blocks.items():
            if name.startswith("orb:"):
                om = c.orbit_model or TleAgeErrorModel()
                p[sl, sl] = om.prior_cov(self.n_sat.get(name[4:], 1.05e-3), c.tle_age_days)
        return p

    def _q_drift(self) -> float:
        c = self.cfg
        if c.q_drift is not None:
            return c.q_drift
        if c.oscillator is not None:
            return float(C**2 * 2 * math.pi**2 * c.oscillator.h_m2)
        return 0.0

    def transition(self, dt: float) -> tuple[F64, F64]:
        n = self.lay.size
        f = np.eye(n)
        q = np.zeros((n, n))
        p, v = self.lay["pos"], self.lay["vel"]
        if self.cfg.motion in ("cv", "orbit"):
            f[p, v] = np.eye(3) * dt
            qa = self.cfg.q_acc
            q[p, p] = np.eye(3) * qa * dt**3 / 3
            q[p, v] = q[v, p] = np.eye(3) * qa * dt**2 / 2
            q[v, v] = np.eye(3) * qa * dt
        elif self.cfg.motion == "static":
            q[p, p] = np.eye(3) * self.cfg.q_pos_static * dt
        else:
            raise ValueError(self.cfg.motion)
        qd = self._q_drift()
        osc = self.cfg.oscillator
        sb = C**2 * osc.h0 / 2 if osc is not None else 0.0  # white FM -> bias random walk [m^2/s]
        for name, sl in self.lay.blocks.items():
            if name.startswith("drift:"):
                q[sl, sl] = qd * dt
                fe = name.split(":", 1)[1]
                for bname, bsl in self.lay.blocks.items():
                    if bname.startswith(f"bias:{fe}:"):
                        f[bsl, sl] = dt
                        q[bsl, bsl] = sb * dt + qd * dt**3 / 3
                        q[bsl, sl] = q[sl, bsl] = qd * dt**2 / 2
            elif name.startswith("df:"):
                q[sl, sl] = self.cfg.q_sat * dt
            elif name.startswith("orb:"):
                f[sl, sl] = cw_stm(self.n_sat.get(name[4:], 1.05e-3), dt)
                q[sl, sl] = (self.cfg.orbit_model or TleAgeErrorModel()).process_noise(dt)
            elif name == "iono_scale":
                phi = np.exp(-dt / self.cfg.iono_scale_tau_s)
                f[sl, sl] = phi
                q[sl, sl] = self.cfg.iono_scale_sigma**2 * (1 - phi**2)
        return f, q

    def predict_to(self, t: float) -> F64:
        dt = 0.0 if self.t is None else t - self.t
        f, q = self.transition(dt)
        if dt > 0 and self.cfg.motion == "orbit":
            from leo_pnt.orbits.ecef_dynamics import step_with_stm

            pv = np.r_[
                np.arange(self.lay["pos"].start, self.lay["pos"].stop),
                np.arange(self.lay["vel"].start, self.lay["vel"].stop),
            ]
            s1, phi = step_with_stm(self.x[pv], dt)
            f[np.ix_(pv, pv)] = phi
            x_new = f @ self.x
            x_new[pv] = s1
            self.x = x_new
            self.P = f @ self.P @ f.T + q
        elif dt > 0:
            self.x = f @ self.x
            self.P = f @ self.P @ f.T + q
        self.t = t
        return f

    def update(
        self, batch: ObservationBatch, sat_pos: F64, sat_vel: F64, sat_clock_m: F64 | None = None
    ) -> tuple[float, int, int]:
        h, big_h = self.measurement(batch, sat_pos, sat_vel, sat_clock_m)
        r = batch.sigma**2
        y = batch.value - h
        s_diag = np.einsum("ij,jk,ik->i", big_h, self.P, big_h) + r
        nis_row = y**2 / s_diag
        keep = np.ones(y.size, dtype=bool)
        if 0.0 < self.cfg.gate_p < 1.0:
            keep = nis_row <= chi2.ppf(self.cfg.gate_p, 1)
        fde = self.cfg.fde_p_fa > 0.0
        self._last_hpl = math.nan
        self._last_excluded = []
        if fde and keep.any():
            idx = np.flatnonzero(keep)
            s_full = big_h[idx] @ self.P @ big_h[idx].T + np.diag(r[idx])
            kf, _, _ = innovation_fde(
                y[idx], s_full, self.cfg.fde_p_fa, self.cfg.fde_max_exclusions, groups=batch.sat[idx]
            )
            self._last_excluded = sorted({batch.sat_ids[j] for j in batch.sat[idx[~kf]]})
            keep[idx[~kf]] = False
        cf = self.cfg.consistency_frontend
        if cf is not None:
            on_cf = (
                batch.frontend == batch.frontends.index(cf)
                if cf in batch.frontends
                else np.zeros(len(batch), dtype=bool)
            )
            if self.alarm:
                keep &= ~on_cf
            else:
                self._consistency_test(batch, y, big_h, r, keep & ~on_cf)
        if not keep.any():
            return math.nan, 0, int(y.size)
        hk, yk, rk = big_h[keep], y[keep], r[keep]
        s = hk @ self.P @ hk.T + np.diag(rk)
        k = np.linalg.solve(s, hk @ self.P).T
        self.x = self.x + k @ yk
        i_kh = np.eye(self.lay.size) - k @ hk
        self.P = i_kh @ self.P @ i_kh.T + (k * rk) @ k.T
        self.P = 0.5 * (self.P + self.P.T)
        nis = float(yk @ np.linalg.solve(s, yk))
        if fde:
            rot = self.enu_rot if self.enu_rot is not None else np.eye(3)
            ps = self.lay["pos"]
            p_en = (rot @ self.P[ps, ps] @ rot.T)[:2, :2]
            k_en = (rot @ k[ps])[:2]
            self._last_hpl = ekf_hpl(p_en, k_en, s, self.cfg.fde_p_fa, self.cfg.pl_p_md, self.cfg.pl_p_ff)
        return nis, int(keep.sum()), int((~keep).sum())

    def _consistency_test(
        self, batch: ObservationBatch, y: F64, big_h: F64, r: F64, ref: NDArray[np.bool_]
    ) -> None:
        if ref.any():
            hr = big_h[ref]
            s = hr @ self.P @ hr.T + np.diag(r[ref])
            self._cons.append((float(y[ref] @ np.linalg.solve(s, y[ref])), int(ref.sum())))
        w = self.cfg.consistency_window
        if len(self._cons) >= w:
            win = self._cons[-w:]
            tot, dof = sum(a for a, _ in win), sum(b for _, b in win)
            if dof > 0 and tot > chi2.ppf(1.0 - self.cfg.consistency_p_fa, dof):
                self.alarm = True
                self.alarm_t = float(batch.t_s[0]) if len(batch) else self.t

    def measurement(
        self, batch: ObservationBatch, sat_pos: F64, sat_vel: F64, sat_clock_m: F64 | None = None
    ) -> tuple[F64, F64]:
        """Predicted rows and Jacobian, including the v2 orbit-error and ionosphere terms."""
        lay, x = self.lay, self.x
        orb_rows: list[tuple[NDArray[np.bool_], slice]] = []
        sp, sv = sat_pos, sat_vel
        maps = None
        if any(n.startswith("orb:") for n in lay.blocks):
            q, nn = ric_basis(sat_pos, sat_vel)
            maps = ecef_maps(q, nn)
            sp, sv = sat_pos.copy(), sat_vel.copy()
            for j, sid in enumerate(batch.sat_ids):
                key = f"orb:{sid}"
                if not lay.has(key):
                    continue
                m = batch.sat == j
                if not m.any():
                    continue
                dx = x[lay[key]]
                sp[m] += maps[0][m] @ dx[:3]
                sv[m] += maps[1][m] @ dx[:3] + maps[2][m] @ dx[3:]
                orb_rows.append((m, lay[key]))
        h, big_h = predict(lay, x, batch, sp, sv, sat_clock_m, self.cfg.light_time, bias_rate=False)
        if maps is not None and orb_rows:
            h_rs = -big_h[:, lay["pos"]]
            h_vs = -big_h[:, lay["vel"]] if lay.has("vel") else np.zeros_like(h_rs)
            for m, sl in orb_rows:
                big_h[np.ix_(m, np.arange(sl.start, sl.start + 3))] = np.einsum(
                    "ri,rij->rj", h_rs[m], maps[0][m]
                ) + np.einsum("ri,rij->rj", h_vs[m], maps[1][m])
                big_h[np.ix_(m, np.arange(sl.start + 3, sl.stop))] = np.einsum(
                    "ri,rij->rj", h_vs[m], maps[2][m]
                )
        if self.cfg.iono is not None:
            r_rx = x[lay["pos"]]
            lon = float(np.arctan2(r_rx[1], r_rx[0]))
            utc_h = self.utc0_h + batch.t_s / 3600.0
            delay, rate = self.cfg.iono.delay_and_rate(
                sp, sv, np.broadcast_to(r_rx, sp.shape), utc_h, lon, batch.carrier_hz
            )
            term = np.zeros(h.size)
            dop = batch.kind == K_DOP
            term[dop] = batch.carrier_hz[dop] / C * rate[dop]
            prr = batch.kind == K_PRR
            term[prr] = -rate[prr]
            pr = batch.kind == K_PR
            term[pr] = delay[pr]
            k = x[lay["iono_scale"]][0] if lay.has("iono_scale") else 0.0
            h += (1.0 + k) * term
            if lay.has("iono_scale"):
                big_h[:, lay["iono_scale"].start] = term
        return h, big_h

    def aux_update(self, big_h: F64, z: F64, r: F64, frontend: str | None = None) -> bool:
        """Linear update with a direct state observation ``z = H x + v`` (loose GNSS fix, barometer).

        Skipped (returns False) once the consistency alarm has fired for ``frontend``.
        """
        if self.alarm and frontend is not None and frontend == self.cfg.consistency_frontend:
            return False
        y = z - big_h @ self.x
        s = big_h @ self.P @ big_h.T + np.diag(r)
        k = np.linalg.solve(s, big_h @ self.P).T
        self.x = self.x + k @ y
        i_kh = np.eye(self.lay.size) - k @ big_h
        self.P = i_kh @ self.P @ i_kh.T + (k * r) @ k.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def run(
        self,
        batch: ObservationBatch,
        sat_pos: F64,
        sat_vel: F64,
        sat_clock_m: F64 | None = None,
        aux: dict[int, list[tuple[F64, F64, F64, str | None]]] | None = None,
    ) -> EKFResult:
        """Process all epochs of ``batch`` in time order (``sat_pos``/``sat_vel`` per row).

        ``aux`` maps an epoch index to extra linear observations (H, z, R diagonal, front end),
        applied after the batch rows of that epoch; epochs with only aux data are processed too.
        """
        h = self.hist
        aux = aux or {}
        for k in np.union1d(np.unique(batch.t_idx), np.array(sorted(aux), dtype=int)):
            m = batch.t_idx == k
            t = float(batch.epochs_s[k])
            f = self.predict_to(t)
            h.t_s.append(t)
            h.f.append(f)
            h.x_pred.append(self.x.copy())
            h.p_pred.append(self.P.copy())
            if m.any():
                nis, nu, nr = self.update(
                    batch.select(m), sat_pos[m], sat_vel[m], None if sat_clock_m is None else sat_clock_m[m]
                )
            else:
                nis, nu, nr = math.nan, 0, 0
                self._last_hpl, self._last_excluded = math.nan, []
            for big_h, z, r, fe in aux.get(int(k), []):
                self.aux_update(big_h, z, r, fe)
            h.x_upd.append(self.x.copy())
            h.p_upd.append(self.P.copy())
            h.nis.append(nis)
            h.n_used.append(nu)
            h.n_rejected.append(nr)
            h.hpl_m.append(self._last_hpl)
            h.excluded.append(list(self._last_excluded))
            h.alarm.append(self.alarm)
        return EKFResult(self.lay, h, self.x, self.P)


def rts_smooth(res: EKFResult) -> tuple[F64, F64]:
    """Rauch-Tung-Striebel smoothed states and covariances, shape (n_epochs, n) and (n_epochs, n, n)."""
    h = res.history
    n = len(h.t_s)
    xs = np.array(h.x_upd)
    ps = np.array(h.p_upd)
    for k in range(n - 2, -1, -1):
        f = h.f[k + 1]
        pp = h.p_pred[k + 1]
        g = np.linalg.solve(pp.T, (ps[k] @ f.T).T).T  # P_k F^T P_pred^-1
        xs[k] = xs[k] + g @ (xs[k + 1] - h.x_pred[k + 1])
        ps[k] = ps[k] + g @ (ps[k + 1] - pp) @ g.T
        ps[k] = 0.5 * (ps[k] + ps[k].T)
    return xs, ps
