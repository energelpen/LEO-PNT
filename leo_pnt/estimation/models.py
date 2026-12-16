"""Measurement functions and analytic Jacobians for the estimators (brief Section 6).

State conventions (internal, chosen for conditioning):

- receiver position/velocity: ECEF metres / metres per second;
- clock drift per front end ``D_k = c * (dtdot_r + LO_k)`` [m/s];
- clock bias per (front end, GNSS system) ``B = c * dt_r`` [m];
- satellite transmit frequency offset ``S_j = c * dtdot_s,j`` [m/s].

Predicted observables:

    DOPPLER           -(f/c) * (rho_dot + D_k - S_j)                [Hz]
    PSEUDORANGE_RATE  rho_dot + D_k - S_j                           [m/s]
    DOPPLER_RATE      -(f/c) * rho_ddot                              [Hz/s]
    PSEUDORANGE       rho + B + D_k * t - c * dt_s                   [m]

(in the static batch the bias is ``B`` at the batch start and grows with the front end's drift;
filters set ``bias_rate=False`` and propagate ``B`` themselves.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from leo_pnt.channel.doppler import RangeRate, range_rate, range_rate_jacobians
from leo_pnt.core.constants import OMEGA_E, C
from leo_pnt.core.types import ObsKind
from leo_pnt.sim.measurement_sim import KIND_INDEX, ObservationBatch

F64 = NDArray[np.float64]

K_DOP = KIND_INDEX[ObsKind.DOPPLER]
K_PRR = KIND_INDEX[ObsKind.PSEUDORANGE_RATE]
K_DOPR = KIND_INDEX[ObsKind.DOPPLER_RATE]
K_PR = KIND_INDEX[ObsKind.PSEUDORANGE]

_W = np.array([[0.0, -OMEGA_E, 0.0], [OMEGA_E, 0.0, 0.0], [0.0, 0.0, 0.0]])  # skew(omega)


@dataclass
class StateLayout:
    """Named blocks of a state vector."""

    blocks: dict[str, slice] = field(default_factory=dict)
    size: int = 0

    def add(self, name: str, n: int) -> slice:
        if name in self.blocks:
            return self.blocks[name]
        s = slice(self.size, self.size + n)
        self.blocks[name] = s
        self.size += n
        return s

    def has(self, name: str) -> bool:
        return name in self.blocks

    def __getitem__(self, name: str) -> slice:
        return self.blocks[name]

    def names(self) -> list[str]:
        return list(self.blocks)


def static_layout(
    batch: ObservationBatch,
    estimate_sat_freq: bool = False,
    estimate_velocity: bool = False,
) -> StateLayout:
    lay = StateLayout()
    lay.add("pos", 3)
    if estimate_velocity:
        lay.add("vel", 3)
    used_fe = sorted(set(batch.frontend.tolist()))
    dop_rows = np.isin(batch.kind, [K_DOP, K_PRR])
    for fe in used_fe:
        if np.any(dop_rows & (batch.frontend == fe)):
            lay.add(f"drift:{batch.frontends[fe]}", 1)
    pr = batch.kind == K_PR
    if pr.any():
        for fe in used_fe:
            for sysname in sorted(
                {batch.constellations[s] for s in batch.sat[pr & (batch.frontend == fe)].tolist()}
            ):
                lay.add(f"bias:{batch.frontends[fe]}:{sysname}", 1)
    if estimate_sat_freq:
        for s in sorted(set(batch.sat[dop_rows].tolist())):
            lay.add(f"df:{batch.sat_ids[s]}", 1)
    return lay


def gather(arr: F64, batch: ObservationBatch) -> F64:
    """(n_sat, n_t, 3) -> per-row (M, 3)."""
    out: F64 = arr[batch.sat, batch.t_idx]
    return out


def _rho_ddot_jacobian_rr(rr: RangeRate, a_rel: F64) -> F64:
    """d rho_ddot / d r_r for a receiver fixed in ECEF (inertial velocity omega x r_r)."""
    u = rr.los
    rho = rr.rho_m[:, None]
    v = rr.v_s_tx - rr.v_r_in
    uv = np.sum(u * v, axis=1, keepdims=True)
    ua = np.sum(u * a_rel, axis=1, keepdims=True)
    # du/dr_r = -(I - u u^T)/rho ; dv/dr_r = -W ; d a_rel/dr_r = -W W ; d rho/dr_r = -u
    du_t_a = -(a_rel - ua * u) / rho  # a^T du/dr_r
    ww = _W @ _W
    u_da = -(u @ ww)  # u^T d a_rel / d r_r
    v_dv = -(v @ _W)  # v^T dv/dr_r
    u_dv = -(u @ _W)
    v_du = -(v - uv * u) / rho
    t = (np.sum(v * v, axis=1, keepdims=True) - uv**2) / rho
    d_t = (2 * v_dv - 2 * uv * (v_du + u_dv)) / rho + t * u / rho
    out: F64 = du_t_a + u_da + d_t
    return out


def predict(
    layout: StateLayout,
    x: F64,
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    sat_clock_m: F64 | None = None,
    light_time: bool = True,
    bias_rate: bool = True,
) -> tuple[F64, F64]:
    """Predicted observations ``h`` (M,) and Jacobian ``H`` (M, n) at state ``x``.

    ``sat_pos``/``sat_vel`` are per-row (M, 3) ECEF states at the receive epochs (see
    :func:`gather`); ``sat_clock_m`` is per-row ``c * dt_s`` for pseudoranges.
    """
    m = len(batch)
    r_r = np.broadcast_to(x[layout["pos"]], (m, 3))
    v_r = np.broadcast_to(x[layout["vel"]], (m, 3)) if layout.has("vel") else np.zeros((m, 3))
    rr = range_rate(sat_pos, sat_vel, r_r, v_r, light_time=light_time)
    d_rr, d_vr, _, _ = range_rate_jacobians(rr)
    h = np.zeros(m)
    big_h = np.zeros((m, layout.size))
    f_c = batch.carrier_hz / C
    k = batch.kind
    fe_names = batch.frontends

    drift = np.zeros(m)
    drift_cols = np.full(m, -1)
    for i, name in enumerate(fe_names):
        key = f"drift:{name}"
        if layout.has(key):
            rows = batch.frontend == i
            drift[rows] = x[layout[key]][0]
            drift_cols[rows] = layout[key].start
    sat_df = np.zeros(m)
    sat_cols = np.full(m, -1)
    for j, sid in enumerate(batch.sat_ids):
        key = f"df:{sid}"
        if layout.has(key):
            rows = batch.sat == j
            sat_df[rows] = x[layout[key]][0]
            sat_cols[rows] = layout[key].start

    pos_cols = layout["pos"]
    vel_cols = layout["vel"] if layout.has("vel") else None

    # Doppler / pseudorange rate
    for kind, scale in ((K_DOP, -1.0), (K_PRR, 1.0)):
        rows = np.flatnonzero(k == kind)
        if rows.size == 0:
            continue
        sc = scale * (f_c[rows] if kind == K_DOP else np.ones(rows.size))
        h[rows] = sc * (rr.rho_dot_mps[rows] + drift[rows] - sat_df[rows])
        big_h[rows, pos_cols] = sc[:, None] * d_rr[rows]
        if vel_cols is not None:
            big_h[rows, vel_cols] = sc[:, None] * d_vr[rows]
        has_d = drift_cols[rows] >= 0
        big_h[rows[has_d], drift_cols[rows[has_d]]] = sc[has_d]
        has_s = sat_cols[rows] >= 0
        big_h[rows[has_s], sat_cols[rows[has_s]]] = -sc[has_s]

    rows = np.flatnonzero(k == K_DOPR)
    if rows.size:
        h[rows] = -f_c[rows] * rr.rho_ddot_mps2[rows]
        sub = RangeRate(
            rr.rho_m[rows],
            rr.rho_dot_mps[rows],
            rr.rho_ddot_mps2[rows],
            rr.los[rows],
            rr.r_s_tx[rows],
            rr.v_s_tx[rows],
            rr.v_r_in[rows],
            rr.a_rel[rows],
        )
        big_h[rows, pos_cols] = -f_c[rows][:, None] * _rho_ddot_jacobian_rr(sub, sub.a_rel)

    rows = np.flatnonzero(k == K_PR)
    if rows.size:
        clk = np.zeros(rows.size) if sat_clock_m is None else sat_clock_m[rows]
        h[rows] = rr.rho_m[rows] - clk
        big_h[rows, pos_cols] = -rr.los[rows]
        for r in rows:
            key = f"bias:{fe_names[batch.frontend[r]]}:{batch.constellations[batch.sat[r]]}"
            col = layout[key].start
            h[r] += x[col]
            big_h[r, col] = 1.0
            if drift_cols[r] >= 0 and bias_rate:  # bias grows with the clock drift: B(t) = B0 + D t
                h[r] += drift[r] * batch.t_s[r]
                big_h[r, drift_cols[r]] = batch.t_s[r]
    return h, big_h


def numeric_jacobian(
    layout: StateLayout,
    x: F64,
    batch: ObservationBatch,
    sat_pos: F64,
    sat_vel: F64,
    steps: Sequence[float] | None = None,
) -> F64:
    """Central finite-difference Jacobian (for tests)."""
    n = layout.size
    out = np.zeros((len(batch), n))
    st = steps or [1.0] * n
    for j in range(n):
        e = np.zeros(n)
        e[j] = st[j]
        hp, _ = predict(layout, x + e, batch, sat_pos, sat_vel)
        hm, _ = predict(layout, x - e, batch, sat_pos, sat_vel)
        out[:, j] = (hp - hm) / (2 * st[j])
    return out
