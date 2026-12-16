# Measurement models

Implemented in `leo_pnt/channel/doppler.py` (physics) and `leo_pnt/estimation/models.py`
(state-space measurement functions and Jacobians). SI units; ECEF (ITRS) unless stated.

## Sign convention (fixed project-wide)

    f_D = f_received - f_carrier = -(f_c / c) * rho_dot

An **approaching** satellite (`rho_dot < 0`) gives **positive** Doppler; tested in
`tests/test_doppler_models.py::test_sign_convention_approach_positive`. u-blox `doMes`
uses the same convention.

## Geometry with light time and Earth rotation

Input: satellite ECEF state `(r_s, v_s)` at the receive epoch `t_rx`, receiver ECEF state
`(r_r, v_r)` at `t_rx`.

1. Transmit time `t_tx = t_rx - tau`, `tau = rho / c`, solved by fixed-point iteration (3 passes).
2. Satellite state at `t_tx` from a 2nd-order Taylor expansion with the ECEF acceleration
   (two-body + J2 + Coriolis + centrifugal); truncation error < 1 µm for |tau| < 15 ms.
3. Rotate by the Sagnac angle `omega_E * tau` into the frame aligned with ECEF at `t_rx`.
4. Work in that inertial snapshot frame: satellite inertial velocity `R(omega tau)(v_e + omega x r_e)`,
   receiver inertial velocity `v_r + omega x r_r`.
5. Range rate with the exact light-time derivative:

       rho_dot = (u . V_s - u . V_r) / (1 + u . V_s / c)

   The denominator is a ~2 mm/s effect for Orbcomm geometry.
6. Range acceleration: `rho_ddot = u . (A_s - A_r) + (|v_rel|^2 - (u . v_rel)^2) / rho`.

Validation (`test_light_time_range_rate_vs_exact_sgp4`): against finite differences of the exact
light-time range built from SGP4, the light-time correction agrees to < 0.5 mm/s. The absolute
agreement is limited to a few mm/s because SGP4's analytic velocity is not exactly the
derivative of its position.

## Observables and clock terms

With `D_k = c (dtdot_r + LO_k)` (front-end drift, m/s), `S_j = c dtdot_s,j` (satellite
frequency offset, m/s) and `B = c dt_r` (m):

| Observable | Model |
|---|---|
| Doppler [Hz] | `-(f/c) (rho_dot + D_k - S_j)` |
| Pseudorange rate [m/s] | `rho_dot + D_k - S_j` |
| Doppler rate [Hz/s] | `-(f/c) rho_ddot` |
| Pseudorange [m] | `rho + B + D_k t - c dt_s` (static batch: bias grows with the drift) |

Ionosphere, troposphere and orbit-error terms are added in Week 6.

## Jacobians (analytic, finite-difference tested)

- `d rho_dot / d r_r = -(v_rel - (u.v_rel) u)/rho - u x omega`
- `d rho_dot / d v_r = -u`
- `d rho_dot / d r_s = +(v_rel - (u.v_rel) u)/rho + u x omega`, `d rho_dot / d v_s = +u`
- `d rho / d r_r = -u`
- `d rho_ddot / d r_r`: closed form in `estimation/models.py::_rho_ddot_jacobian_rr`

The `u x omega` terms come from the `omega x r` parts of the inertial velocities; they are about
1% of the geometric term at LEO ranges. Light-time factors (O(v/c)) are left out of the
Jacobians.

## Second-order effects not modelled

Transverse Doppler and the gravitational frequency shift (~1e-10 fractional, ~0.04 Hz at
137 MHz) are nearly constant per satellite, so the satellite frequency-offset state absorbs them.
