# Week 5: EKF v1, NIS gating, RTS smoother, NEES/NIS consistency

Status:
- **Software and simulation: complete.**
- **EKF vs batch vs RTS on real data: PENDING HARDWARE** (needs the Week 3/4 rooftop
  recordings; steps at the end).

## Built

- `estimation/ekf.py`: EKF v1 (design in [`docs/EKF_DESIGN.md`](../EKF_DESIGN.md)).
  - States: receiver position and velocity, per-front-end clock drift (+ bias with
    pseudoranges), and per-satellite transmit-frequency offsets.
  - Static or constant-velocity motion.
  - Oscillator process noise from Allan parameters.
  - Per-row NIS gate, Joseph-form update, stored history.
  - `rts_smooth()`: Rauch-Tung-Striebel smoother.
- `sim/ekf_runner.py`: Monte Carlo comparison of EKF, RTS and static batch LS.
  - Truth: an independent random-walk oscillator per front end, with the initial state drawn
    from the filter prior.
  - Reported: NEES/NIS against χ² bands, final errors, and RMS error vs filter σ over time.
- Scenario fields: `estimator.oscillator`, `motion`, `sat_freq_rw_psd`, `nis_gate_p`,
  `init_clock_bias_sigma_s`.
  - `leo-pnt sim` runs `type: ekf` scenarios and has a new `--seed` override.
  - Plots: `nees.png`, `ekf_error_sigma.png`, `rts_error_sigma.png`.
- Three new scenarios: `ekf_orbcomm_static.yaml` (TCXO), `ekf_orbcomm_static_ocxo.yaml`, and
  `ekf_gnss_orbcomm_tight.yaml` (tight GPS L1 pseudorange + Doppler with Orbcomm Doppler).

## Tests

`tests/test_week5_ekf.py`, 5 tests:
- The filter's clock Q equals `c²·q_matrix` of the oscillator model.
- With no process noise, the EKF's final position equals the batch LS solution (within 0.2σ)
  and the σ agree within 10%.
- RTS with a static model smooths back to the final estimate, and P stays symmetric positive
  definite.
- The NIS gate rejects a 200σ outlier.
- A 25-run tight GNSS+LEO Monte Carlo is consistent: NEES/n is 0.8–1.25 and NIS/dof is 0.9–1.1.

Full suite: 97 passed, 1 skipped (network). `ruff check .`, `ruff format --check` and `mypy leo_pnt` (strict) are clean.

## Results (all SIMULATED; 100 runs each; `results/2026-12-16_week05_*`)

Common setup:
- Greenwich test site, static receiver.
- Initial position σ = 1 km per axis, with the start drawn from the prior.
- Orbcomm Doppler σ = 0.5 Hz; satellite offsets σ = 2×10⁻⁸ (estimated).
- Main runs from commit `999a90b`, seed checks from `ad2fd14`.

| Scenario | Data | EKF final horiz. RMS | EKF mean 1σ E / N | Batch LS horiz. RMS | Batch χ²/dof | NEES/n (EKF, RTS) | NIS/dof |
|---|---|---|---|---|---|---|---|
| `ekf_orbcomm_static` (TCXO, 6 h, 0.1 Hz) | 972 Doppler | **179 m** | 66 / 163 m | 6 048 m | 41.5 | 0.99, 1.03 | 1.00 |
| `ekf_orbcomm_static_ocxo` (OCXO, 6 h) | 972 Doppler | **56 m** | 20 / 64 m | 293 m | 1.09 | 0.94, 0.89 | 1.00 |
| `…_ocxo_seed11` | same | 68 m | | 233 m | | 1.08, 1.07 | 1.00 |
| `…_ocxo_seed12` | same | 62 m | | 297 m | | 1.03, 1.01 | 1.00 |
| `ekf_gnss_orbcomm_tight` (TCXO ×2, 1 h, 0.2 Hz) | 12 403 GPS PR+Doppler, Orbcomm Doppler | **0.11 m** | 0.06 / 0.08 m | 123 m | 2.0×10⁵ | 1.03, 1.05 | 1.00 |

What the numbers show:

1. **The EKF is statistically consistent.**
   - Time-averaged NEES/n is 0.94–1.08 in all five runs, and NIS/dof is 1.00 in all.
   - The MC RMS error follows the filter's 1σ (`ekf_error_sigma.png`). For example, TCXO
     Orbcomm-only: RMS E/N/U = 71/165/166 m vs mean σ 66/163/160 m.
   - The per-epoch "fraction in band" varies from 50% to 98% between OCXO seeds. That is
     expected for a static state: successive epochs are almost the same random variable
     (see `EKF_DESIGN.md`).
2. **A constant-drift batch fails with realistic oscillators.**
   - The Week 2 batch model (B₀ + D·t, D constant) is wrong when the oscillator random-walks.
   - TCXO over 6 h: the drift wanders by about 28 m/s 1σ from the oscillator model (≈ 13 Hz at 137 MHz). The batch is
     34× worse than the EKF, with χ²/dof = 41.5.
   - Even with an OCXO the drift moves ≈ 1.2 m/s 1σ in 6 h, comparable to the 0.5 Hz noise. The
     batch χ² looks fine (1.09), but the position is biased 3.4–5.2× worse than the EKF.
   - With GPS pseudoranges the batch χ² is 2×10⁵, so the bias model breaks completely.
   - When the clock really is constant (test above), EKF and batch agree, as they should.
3. **RTS gives the same final static position as the EKF** (as expected for a static
   receiver). Its benefit is the early epochs (`rts_error_sigma.png`). It matters for moving
   receivers and for the time-varying clock and orbit states coming in Week 6.
4. **Tight GNSS+LEO** works in one filter, with separate front-end clocks and a GPS bias, and
   stays consistent.
   - The 0.11 m is **only a filter check**: white-noise pseudoranges and no satellite clock,
     ionosphere, troposphere or multipath errors. It is not a performance figure.
   - The full GNSS-only / LEO-only / loose / tight comparison (brief Section 16.4) is Week 10.

Reproduce:

```
leo-pnt sim --scenario configs/scenarios/ekf_orbcomm_static.yaml --save week05_ekf_orbcomm_static
leo-pnt sim --scenario configs/scenarios/ekf_orbcomm_static_ocxo.yaml --save week05_ekf_orbcomm_static_ocxo
leo-pnt sim --scenario configs/scenarios/ekf_orbcomm_static_ocxo.yaml --seed 11 --save week05_ekf_orbcomm_static_ocxo_seed11
leo-pnt sim --scenario configs/scenarios/ekf_orbcomm_static_ocxo.yaml --seed 12 --save week05_ekf_orbcomm_static_ocxo_seed12
leo-pnt sim --scenario configs/scenarios/ekf_gnss_orbcomm_tight.yaml --save week05_ekf_gnss_orbcomm_tight
```

## Not done this week (honest list)

- EKF on real data needs the real recordings (below).
- The NIS gate is implemented and tested on an injected outlier but turned off in the
  consistency Monte Carlo runs. Its false-alarm rate on real data is still to be measured.
- The oscillator parameters are literature values, not measured.

## PENDING HARDWARE

1. **Oscillator characterisation.** With the rooftop SDR and a GNSS receiver both running:
   record a strong steady carrier (or the GNSS receiver's clock-drift output) for ≥ 2 h. The
   Allan deviation of the SDR's frequency offset gives h₀ and h₋₂ for `sim/clocks.py`. A GPSDO,
   if available, is the cleaner reference.
2. With the Week 4 real Orbcomm observations (`week04_process_real`): run the EKF/RTS on the
   same data as the static fix and save as REAL DATA against the surveyed rooftop position.
   (The `leo-pnt fix` command handles the batch side.) The CLI hook for EKF on recorded
   observations will be added together with the Week 6 orbit-error states, since TLE error
   dominates real data.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 5`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![week05_ekf_orbcomm_static: Monte Carlo RMS error vs filter 1σ, with the batch LS RMS.](figures/WEEK_05/w5_error_sigma_orbcomm_tcxo.png)

*week05_ekf_orbcomm_static: Monte Carlo RMS error vs filter 1σ, with the batch LS RMS.*

![week05_ekf_orbcomm_static: mean NEES with the 95% band.](figures/WEEK_05/w5_nees_orbcomm_tcxo.png)

*week05_ekf_orbcomm_static: mean NEES with the 95% band.*

![week05_ekf_gnss_orbcomm_tight: Monte Carlo RMS error vs filter 1σ, with the batch LS RMS.](figures/WEEK_05/w5_error_sigma_tight.png)

*week05_ekf_gnss_orbcomm_tight: Monte Carlo RMS error vs filter 1σ, with the batch LS RMS.*

![week05_ekf_gnss_orbcomm_tight: mean NEES with the 95% band.](figures/WEEK_05/w5_nees_tight.png)

*week05_ekf_gnss_orbcomm_tight: mean NEES with the 95% band.*

![Final accuracy of EKF, RTS and constant-drift batch LS, and NEES/NIS consistency per scenario.](figures/WEEK_05/w5_compare.png)

*Final accuracy of EKF, RTS and constant-drift batch LS, and NEES/NIS consistency per scenario.*

<!-- figures:end -->
