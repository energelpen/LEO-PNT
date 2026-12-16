# Week 6: EKF v2 with orbit-error and ionosphere states

Status:
- **Software and simulation: complete.**
- **High-fidelity orbit truth (Orekit): waiting for the owner's approval** to install
  Orekit. Until then, the truth orbit error is the RIC/Clohessy-Wiltshire model below.
- **EKF v2 on real data: PENDING HARDWARE** (needs the rooftop recordings; steps at the end).
- **Iridium patch full-wave check (openEMS):** openEMS is installed and the model runs. The
  tuning study is still in progress and is reported separately when its results are saved.

## Built

- `orbits/orbit_error.py`: the TLE orbit-error model.
  - `ric_basis(r, v)`: radial / in-track / cross-track frame.
  - `cw_stm(n, dt)`: Clohessy-Wiltshire state-transition matrix.
  - `apply_error(r, v, dx)`: maps a RIC error into ECEF position and velocity, including
    Earth rotation.
  - `TleAgeErrorModel`: prior covariance that grows with TLE age, and process noise.
    Default values are an **ASSUMPTION** (σ_R 100 m, σ_I 1000 m + 1500 m/day,
    σ_C 300 m). They are chosen to match the published order of magnitude for SGP4/TLE
    errors and must be replaced by a fit to precise orbits (Orekit) or real-data residuals.
- `channel/ionosphere.py`: thin-shell ionosphere model (350 km shell, single-layer mapping).
  - Diurnal cosine VTEC: 5 TECU at night, 25 TECU day peak at 14:00 local time
    (**ASSUMPTION**).
  - LEO fraction 0.85: the part of the TEC below an ~800 km satellite (**ASSUMPTION**).
  - Delay I = 40.3·STEC/f² and its rate. The Doppler, range-rate and pseudorange sign
    conventions are tested.
- `estimation/ekf.py` (EKF v2), with two optional state blocks:
  - `orb:<sat>` (6 per satellite): RIC position and velocity error with CW dynamics and the
    TLE-age prior. The Jacobian is the exact chain rule through `apply_error`.
  - `iono_scale` (1): I = (1 + k)·I_model, a Gauss-Markov scale factor on the model.
  - The ionosphere model can be applied as a correction without the scale state.
  - A constant slant TEC per satellite is not observable from Doppler alone, so it is not a
    state.
- `sim/ekf_runner.py`: optional truth errors.
  - Per run, the true orbits are the TLE orbits plus a RIC error drawn from the prior and
    propagated with CW.
  - The true ionosphere is the model times (1 + k), with k ~ N(0, 0.3).
  - Per-block NEES (pos, orb, df, drift, iono_scale) and position-only NEES are reported.
- Scenario fields: `truth_errors.*` and `estimator.orbit_states`, `iono_correction`,
  `iono_scale_state`.
- `leo-pnt report --week N`: rebuilds each week's figures from saved runs (see Figures).

### Three bugs found by the consistency checks

These were found and fixed before the saved runs:

1. The truth-error flag was inverted, so truth errors were never applied.
2. The initial state was drawn from diag(P0) only. This ignored the correlations in the orbit
   prior and gave NIS ≈ 2–3. Fixed with a Cholesky draw from the full P0.
3. The filter prior started at the first observation epoch instead of the scenario start.
   This gave orbit-block NEES ≈ 1.6. Fixed by anchoring the prior at t = 0.

## Tests

`tests/test_week6_orbit_iono.py`, 8 tests:
- The RIC basis is orthonormal.
- The CW transition matrix composes, Φ(a)·Φ(b) = Φ(a+b), and stays bounded.
- The prior's in-track variance grows with TLE age.
- Ionosphere magnitudes are plausible and scale as 1/f².
- The observables reproduce the geometry, and the ionosphere pseudorange delay is positive.
- The orbit-error and ionosphere Jacobians match finite differences within 1%.
- `apply_error` puts an in-track error along the velocity.
- A 12-run, 2 h EKF v2 Monte Carlo is consistent.

`tests/test_report.py`, 2 tests: the figure block is embedded idempotently, and a week's
figure set builds from the fixtures. A missing run is skipped and listed, never invented.

## Results (all SIMULATED; 50 runs each; `results/2026-12-16_week06_ekf_v2_*`)

Common setup:
- Greenwich test site, static receiver, TCXO.
- Orbcomm Doppler only, σ 0.5 Hz, 6 h at 0.1 Hz: 851 epochs, 972 observations.
- Initial position σ 1 km per axis, drawn from the prior.
- Seed 7 in every run (common random numbers).
- The truth has the 1-day TLE orbit error and the ionosphere with a random scale.
- Runs from commit `1cf586e`. Two exceptions:
  - `tle_age_3d` ran with uncommitted changes to the report/CLI code only (marked
    `dirty: true`).
  - `tle_age_7d` ran at `5123b18`. Estimator code is identical in both.

### Ablation: what each model buys

| Variant | Filter models | EKF final horiz. RMS | Filter mean 1σ E / N | NEES/n (all states) | Position NEES/3 (final) | NIS/dof |
|---|---|---|---|---|---|---|
| a | v1 (no orbit or iono models) | 3 727 m | 66 / 163 m | 301 | 376 | 2.34 |
| b | + ionosphere model correction | 3 725 m | 66 / 163 m | 299 | 365 | 2.33 |
| c | + orbit-error states (no iono) | 452 m | 354 / 294 m | 1.52 | 6.4 | 1.02 |
| d | + orbit states + iono model + scale state | **424 m** | 354 / 295 m | **0.96** | 0.79 | **1.005** |

For comparison, Week 5 (`ekf_orbcomm_static`: same setup, truth without orbit or iono
errors) reached 179 m.

What the numbers show:

1. **Orbit error dominates.**
   - A filter that ignores it (a, b) is 9× worse than d, and it is badly overconfident: it
     claims ~180 m while the actual error is ~3.7 km (NEES ≈ 300).
   - The constant-drift batch LS is also wrong on the same data: 6 316 m, χ²/dof 57.8.
2. **The ionosphere model alone does almost nothing (a → b)** while orbit error is
   unmodelled.
   - Once orbit error is estimated, it matters (c → d). Accuracy improves by 6% (452 → 424 m).
   - Consistency is restored: position NEES drops from 6.4 to 0.79. Without the model, the
     ~±1 Hz ionospheric Doppler at 137.5 MHz (see figure) is absorbed into the position.
3. **Variant d is consistent.**
   - NEES/n is 0.96 and NIS/dof is 1.005.
   - The per-block NEES (final) is orbit 0.95, satellite frequency 0.91, drift 1.15 and
     iono scale 1.23. The iono scale is one degree of freedom over 50 runs, so 1.23 is
     inside the 95% band.
   - The position block is slightly conservative (0.79).
4. **The price of honesty:** the filter σ grows from ~170 m (Week 5) to ~460 m horizontal,
   because orbit error and position are partly confounded for a static receiver over 6 h.

### TLE-age sweep (variant d, prior and truth error from the same age)

| TLE age | EKF final horiz. RMS | Filter mean 1σ E / N | NEES/n | Batch LS RMS (χ²/dof) |
|---|---|---|---|---|
| 0 d | 355 m | 271 / 287 m | 0.96 | 6 252 m (48) |
| 1 d | 424 m | 354 / 295 m | 0.96 | 6 316 m (58) |
| 3 d | 437 m | 380 / 297 m | 0.96 | 6 657 m (102) |
| 7 d | 439 m | 386 / 297 m | 0.96 | 8 017 m (286) |

- With orbit states, EKF accuracy degrades only 24% from a fresh TLE to a week-old one.
  Most of the growing in-track error is estimated from the Doppler curves.
- The batch LS without orbit states degrades steadily.
- NEES/n is identical to two decimals across ages. With common random numbers and a
  near-linear problem, the normalised errors are nearly the same draws. Independent seeds
  are a later check, not done here.
- **This depends on the ASSUMED error model.** The truth error here comes from the same
  RIC/CW family that the filter assumes. Real SGP4 errors (drag, along-track bias that is
  not CW-shaped) are the reason for the Orekit check below.

Commands:

```
for v in a b c d; do leo-pnt sim --scenario configs/scenarios/ekf_v2_ablation_$v.yaml --save week06_ekf_v2_ablation_$v; done
for a in 0d 3d 7d; do leo-pnt sim --scenario configs/scenarios/ekf_v2_tle_age_$a.yaml --save week06_ekf_v2_tle_age_$a; done
leo-pnt report --week 6
```

## Not done this week (honest list)

- **Orekit high-fidelity truth: not installed.** It needs the orekit-jpype package, a Java
  runtime and orekit-data, about 150 MB outside the repository. I asked for approval first.
  Once approved: generate precise numerical-propagation truth from the same TLE epochs,
  fit the TLE-age prior to the actual SGP4-vs-numerical differences, and rerun the
  ablation with that truth.
- **Model values are ASSUMPTIONs.** The ionosphere model (diurnal VTEC, LEO fraction) is not
  IRI/NeQuick. Scintillation is not modelled. At the planned rooftop site, strong evening
  equatorial scintillation is expected (post-sunset, equinox seasons). It will show up as
  Doppler noise bursts and loss of lock that this model does not produce.
- Independent-seed repeats of the TLE-age sweep.
- EKF v2 on recorded observations (below).

## PENDING HARDWARE

1. A **fresh TLE file** saved with every real recording (`leo-pnt tle fetch`, same day).
   EKF v2 needs the TLE age as input.
2. With the Week 3/4 rooftop Orbcomm recordings: run `leo-pnt process` and then the EKF v2
   with `orbit_states` and `iono_correction` on. Compare against the surveyed rooftop
   position (≥ 30 min GNSS log) and save as REAL DATA.
3. Log a time-stamped dual-frequency GNSS RINEX at the same time, if the receiver supports
   it. Its TEC estimate checks the ionosphere model at the site.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 6`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Gain from modelling orbit error and the ionosphere: accuracy and honesty of the covariance.](figures/WEEK_06/w6_ablation.png)

*Gain from modelling orbit error and the ionosphere: accuracy and honesty of the covariance.*

![Static Orbcomm accuracy of EKF v2 as the TLE ages (orbit-error prior grows in-track).](figures/WEEK_06/w6_tle_age.png)

*Static Orbcomm accuracy of EKF v2 as the TLE ages (orbit-error prior grows in-track).*

![Ionosphere slant TEC and Doppler error over one pass: comparable to the measurement noise at VHF, ~140× smaller at L-band.](figures/WEEK_06/w6_iono_effect.png)

*Ionosphere slant TEC and Doppler error over one pass: comparable to the measurement noise at VHF, ~140× smaller at L-band.*

![Orbit-error states: random draws from the assumed TLE-age prior propagated with Clohessy-Wiltshire dynamics.](figures/WEEK_06/w6_orbit_error_ric.png)

*Orbit-error states: random draws from the assumed TLE-age prior propagated with Clohessy-Wiltshire dynamics.*

![EKF v2 (variant d): RMS error vs filter σ over time.](figures/WEEK_06/w6_error_sigma_d.png)

*EKF v2 (variant d): RMS error vs filter σ over time.*

<!-- figures:end -->
