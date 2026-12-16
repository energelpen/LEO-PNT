# Week 2: measurement models, simulator, batch LS, Monte Carlo, Walker, ephemeris I/O, GNSS readers

Status: **complete** (software/simulation; no hardware needed).

## Built

- `channel/doppler.py`: range, range rate, Doppler and Doppler rate with light time, Sagnac
  rotation and the exact light-time derivative; analytic Jacobians. See
  `docs/MEASUREMENT_MODELS.md` for the sign convention and equations.
- `estimation/models.py`: state layout and measurement functions for Doppler, pseudorange rate,
  Doppler rate and pseudorange, with analytic Jacobians (front-end drift, per-system clock bias,
  per-satellite frequency-offset states).
- `estimation/batch_ls.py`: static Gauss-Newton/Levenberg-Marquardt solver (scipy), with optional
  satellite-frequency priors, a height constraint and a Huber loss. Fisher information matrix.
- `estimation/observability.py`: CRLB, NEES, a two-sided chi-square consistency test,
  Doppler-DOP and range-DOP.
- `sim/measurement_sim.py`: truth → `ObservationBatch` (columnar, converts to and from
  `Observation`), visibility mask, clock drift, LO offsets, satellite frequency offsets.
- `sim/clocks.py` (two-state Allan-parameter oscillator model; TCXO/OCXO/CSAC profiles are
  literature-typical values, not measured), `sim/scenario.py` (YAML scenarios),
  `sim/monte_carlo.py` (seeded runner), `sim/runner.py`.
- `orbits/provider.py` (`EphemerisSet` protocol: TLE, Walker, tabulated and GNSS broadcast all
  plug in), `orbits/walker.py` (Walker delta/star, multi-shell, J2 secular drift),
  `orbits/interpolate.py` (Lagrange), `orbits/ephemeris_io.py` (CCSDS OEM KVN, CSV and `.mat`
  read/write).
- `sensors/gnss.py` (Sec 16.5, Week 2 items): RINEX 3 nav (GPS/Galileo) → broadcast ephemeris →
  ECEF `SatState` (IS-GPS-200) plus satellite clock; u-blox UBX-RXM-RAWX → `Observation`
  (pseudorange, Doppler, carrier phase); RINEX 3 obs reader (via georinex). GPS is included in
  the measurement simulator (`configs/scenarios/static_gnss_orbcomm.yaml`).
- CLI: `leo-pnt sim --scenario ... [--runs N] [--save NAME]` (error scatter vs CRLB ellipse,
  NEES histogram).
- New fixtures (small): `tests/fixtures/brdc_gps_2026-12-15T12.rnx` (29 GPS records extracted from
  the IGS/BKG daily broadcast file `BRDC00WRD_S_20263490000_01D_MN.rnx`) and
  `tests/fixtures/gps-ops_2026-12-16.tle` (CelesTrak `GROUP=gps-ops`).

## Acceptance criteria (measured)

All **SIMULATED**. Truth orbits are SGP4 of the fixture TLEs, and the estimator uses the same
orbits (no ephemeris, ionosphere or multipath error yet: those come in Week 6). Noise is white,
0.5 Hz Doppler at 1 Hz.

| Criterion | Result | Source |
|---|---|---|
| Static Orbcomm-only scenario recovers truth | 200/200 runs converged from 20 km (1σ per horizontal axis) initial error; horizontal error RMS **10.06 m** (p95 17.2 m), vertical RMS 9.34 m; 6 h, 8 satellites used, 9 745 Doppler obs | `results/2026-12-16_week02_static_sop/metrics.json` |
| Error consistent with CRLB | MC RMS / CRLB σ (E, N, U) = **0.99, 0.93, 0.94**; mean position NEES **2.75**, inside the 95% bounds [2.67, 3.35] for 3 dof × 200 runs | same, `horizontal_errors.png`, `nees.png` |
| Noise-free solution recovers truth | < 1 cm from a 19 km initial error | `tests/test_batch_ls.py` |
| Jacobians pass finite-difference tests | range rate wrt r_r, v_r, r_s, v_s (rtol 1e-5); full models (Doppler, Doppler rate, pseudorange, PR-rate) vs numeric (2e-4 normalised) | `tests/test_doppler_models.py` |

Extra demo (Sec 16 groundwork, **SIMULATED**): GPS L1 pseudorange (3 m) and Doppler (0.1 Hz) plus
Orbcomm Doppler, 1 h: 100/100 converged, horizontal RMS 0.051 m, NEES mean 3.32 within
[2.54, 3.50]. This shows the multi-system machinery (per-front-end drift, per-system bias) is
consistent. The centimetre level is **not** realistic: no atmosphere, multipath or satellite
clock/orbit errors are simulated yet. Source: `results/2026-12-16_week02_static_gnss_orbcomm/`.

Other checks (tests): GPS broadcast ephemeris vs GPS TLE/SGP4 within 10 km over 1 h (a
km-level TLE error is expected); Walker RAAN drift matches the J2 rate; OEM/CSV/.mat round trips
to 1e-5 m; Lagrange interpolation of a 60 s table reproduces SGP4 to < 1 cm.

Tests: 52 passed, 1 skipped (opt-in network). `ruff check .` clean, `mypy --strict` clean
(35 files).

## Reproduce

```bash
leo-pnt sim --scenario configs/scenarios/static_sop.yaml --save week02_static_sop
leo-pnt sim --scenario configs/scenarios/static_gnss_orbcomm.yaml --save week02_static_gnss_orbcomm
pytest -q
```

## Notes / decisions

- Owner decisions recorded in `docs/AUDIT.md`: `main` stays the default branch; no licence;
  the antenna is on a building rooftop. Its approximate (unsurveyed) coordinates are only in the
  git-ignored `configs/site.local.yaml`. The committed template is `configs/site.local.yaml.example`.
  The site is near the equator, so strong evening ionospheric scintillation (equatorial
  anomaly) is expected: this matters for the Week 6 VHF/L-band ionosphere and scintillation
  modelling.
- In the static batch, the pseudorange clock bias grows with the front end's drift state
  (`B + D t`). Without this, a 0.3 ppm drift produced a 324 m/h model error, found while
  building the GNSS demo.
- SGP4's velocity output agrees with the derivative of its position only to a few mm/s. This
  sets a floor for "truth" range-rate comparisons that use SGP4.

## Next (Week 3)

SigMF I/O, pass-driven capture/scheduler, synthetic IQ, FFT acquisition and FLL/PLL tracking,
Orbcomm front end; antenna EM simulations (VHF V-dipole and QFH) per Sec 16.5. The first real
Orbcomm recording needs hardware: it will be listed as PENDING HARDWARE.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 2`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Orbcomm-only static batch LS: Monte Carlo horizontal errors with the CRLB ellipse.](figures/WEEK_02/w2_sop_errors.png)

*Orbcomm-only static batch LS: Monte Carlo horizontal errors with the CRLB ellipse.*

![Orbcomm-only: position NEES histogram against χ²(3).](figures/WEEK_02/w2_sop_nees.png)

*Orbcomm-only: position NEES histogram against χ²(3).*

![GPS + Orbcomm static batch LS: errors with the CRLB ellipse.](figures/WEEK_02/w2_gnss_errors.png)

*GPS + Orbcomm static batch LS: errors with the CRLB ellipse.*

![Monte Carlo RMS error against the Cramér-Rao bound per axis.](figures/WEEK_02/w2_rms_vs_crlb.png)

*Monte Carlo RMS error against the Cramér-Rao bound per axis.*

![Noise-free Doppler curves of the static_sop scenario (the batch LS input before noise).](figures/WEEK_02/w2_doppler_curves.png)

*Noise-free Doppler curves of the static_sop scenario (the batch LS input before noise).*

<!-- figures:end -->
