# Week 7: Meteor-M front end, Orbcomm + Meteor fusion, per-front-end LO states

Status:
- **Software and simulation: complete.**
- **Real Meteor passes: PENDING HARDWARE** (steps at the end).

## Built

- `configs/constellations/meteor.yaml` and `configs/link/meteor_lrpt.yaml`, with the
  fixture `tests/fixtures/meteor_2026-12-16.tle` (CelesTrak `weather` group, METEOR-M2 3
  and METEOR-M2 4). These values are listed as **unverified** in the config:
  - which satellite uses 137.1 MHz and which 137.9 MHz;
  - the LRPT symbol rate (72 ksym/s) and RRC roll-off (0.6);
  - the EIRP (7 dBW, an **ASSUMPTION**).
- `dsp/frontends/meteor.py`: LRPT QPSK carrier recovery with the 4th power.
  - It reuses the Orbcomm pipeline (channelise, acquire around the TLE-predicted Doppler,
    Kalman carrier tracker) with a ~58 kHz channel and 144 kHz decimated rate.
  - Only the carrier is measured; no image data are demodulated.
- `sim/iq_scenario.py`: the synthetic-scene builder now takes the waveform (QPSK, symbol
  rate, roll-off) and fixed per-satellite carriers.
- `leo-pnt meteor-study`: Meteor tracking error and lock vs C/N0 on synthetic IQ from real
  TLE geometry. The EIRP is stepped down to emulate low elevation or a noisy roof.
- Fusion scenarios `ekf_v2_orbcomm_meteor.yaml` (one SDR, shared LO) and
  `ekf_v2_orbcomm_meteor_sep_lo.yaml` (Meteor on a second SDR with its own LO).
  - Per-front-end LO states come from the EKF layout: one clock-drift state per front end.
    In the truth, each front end has its own independent random-walk oscillator.
- Week 7 figure set in `leo-pnt report`.

## Tests

`tests/test_week7_meteor.py`, 3 tests:
- QPSK tracking on 20 s of synthetic IQ: lock > 90%, Doppler error RMS < 0.05 Hz, the tracker σ
  within a factor of 3 of the actual error, and observations labelled `meteor`.
- The decimated band holds the 4th-power tone of the whole acquisition window.
- Both fusion scenarios load. Meteor shares the Orbcomm front end only in the shared-LO case.

Full suite: 110 passed, 1 skipped (network). `ruff check .`, `ruff format --check` and `mypy leo_pnt` (strict) are clean.

## Results (all SIMULATED)

### Meteor carrier tracking vs C/N0 (`results/2026-12-16_week07_meteor_tracking`)

Setup: 20 s around the culmination of the best pass, QFH pattern from Week 3, assumed
LRPT link budget, EIRP stepped down from the assumed value. Commit `4fa8759`.

| Satellite (mean elevation) | True C/N0 [dB-Hz] | Lock | Doppler error RMS | Tracker σ (median) |
|---|---|---|---|---|
| METEOR-M2 3 (48°) | 74.7 | 100% | 0.0035 Hz | 0.0086 Hz |
| | 64.7 | 100% | 0.0072 Hz | 0.011 Hz |
| | 54.7 | 100% | 0.022 Hz | 0.024 Hz |
| | 49.7 | 100% | 0.046 Hz | 0.047 Hz |
| | 44.7 | **0%** | n/a | n/a |
| METEOR-M2 4 (42°) | 73.5 | 100% | 0.0038 Hz | 0.0087 Hz |
| | 63.5 | 100% | 0.0075 Hz | 0.012 Hz |
| | 53.5 | 100% | 0.028 Hz | 0.028 Hz |
| | 48.5 | 99% | 0.10 Hz | 0.058 Hz |
| | 43.5 | **0%** | n/a | n/a |

- The 4th-power tracker stops working between about 44 and 49 dB-Hz. The QPSK signal is
  spread over about 115 kHz, so the in-band SNR is low and the 4th-power squaring loss is
  large.
- Above about 50 dB-Hz the error is far below the 0.5 Hz used in the fusion runs.
- The tracker σ is honest near threshold. At high C/N0 it is about 2.4× conservative.
- At the threshold itself (48.5 dB-Hz) the σ is optimistic by 1.7×.
- What the real link margin is depends on the unverified EIRP and the real roof noise. The
  real-pass recording below settles it.

### Orbcomm + Meteor fusion (50 runs each, same truth errors as Week 6 variant d)

Setup:
- Greenwich test site, static receiver, TCXO, 6 h at 0.1 Hz.
- Truth: 1-day TLE orbit error and the ionosphere with a random scale, for every satellite.
- EKF v2 with orbit-error states for every satellite, the ionosphere model and the scale
  state.
- Doppler σ is 0.5 Hz for every satellite (an **ASSUMPTION**).
- Commit `f9be7a5`.

| Scenario | Doppler obs. | EKF final horiz. RMS | Filter mean 1σ E / N | NEES/n | NIS/dof | Batch LS RMS (χ²/dof) |
|---|---|---|---|---|---|---|
| Orbcomm only (`week06_ekf_v2_ablation_d`) | 972 | 424 m | 354 / 295 m | 0.96 | 1.005 | 6 316 m (58) |
| + Meteor N2-3/N2-4, **one SDR (shared LO)** | 1 089 | **305 m** | 251 / 205 m | 0.97 | 1.003 | 3 790 m (72) |
| + Meteor on a **second SDR (own LO)** | 1 089 | 402 m | 299 / 258 m | 0.95 | 1.000 | 4 103 m (69) |

What the numbers show:

1. **Adding Meteor helps: 28% lower error (424 → 305 m)** from only 117 extra observations,
   about two Meteor passes in 6 h.
   - The polar, sun-synchronous orbits (inclination 98.6–98.7°) give geometry the 45°
     Orbcomm planes do not.
   - The filter stays consistent: NEES/n is 0.97 and NIS/dof is 1.00. The position block
     NEES is 0.96, and the Meteor orbit-error blocks are 0.94.
2. **Use one SDR for both, if it can cover 137.1–137.9 MHz.**
   - With a second receiver, its own unknown LO drift absorbs most of the Meteor
     information: 402 m, only a 5% gain over Orbcomm only.
   - One RTL-SDR at ≥ 1.0 MS/s centred near 137.5 MHz covers Orbcomm and both Meteor
     carriers.
3. The constant-drift batch LS stays inconsistent (χ²/dof 69–72) for the reason given in
   Week 5. The random-walk TCXO needs the filter.

Commands:

```
leo-pnt meteor-study --save week07_meteor_tracking
leo-pnt sim --scenario configs/scenarios/ekf_v2_orbcomm_meteor.yaml --save week07_ekf_v2_orbcomm_meteor
leo-pnt sim --scenario configs/scenarios/ekf_v2_orbcomm_meteor_sep_lo.yaml --save week07_ekf_v2_orbcomm_meteor_sep_lo
leo-pnt report --week 7
```

## Not done this week (honest list)

- An end-to-end synthetic recording holding Orbcomm and Meteor together, processed into one
  EKF run. Each front end is tested separately, and the fusion uses simulated observations.
- The Meteor Doppler σ in the fusion runs is a flat 0.5 Hz. It is not taken from the C/N0
  along each pass.
- The LRPT parameters and frequency assignments are unverified (see the config).
- Evening equatorial scintillation at the planned rooftop site affects Meteor exactly as it
  affects Orbcomm. It is not modelled yet.
- Orekit truth orbits are still waiting for approval (Week 6).

## PENDING HARDWARE

1. With the rooftop VHF antenna (QFH or V-dipole) and RTL-SDR: record one Meteor pass with
   maximum elevation ≥ 40°. Use `leo-pnt passes` with a same-day TLE file, a 1.024 MS/s
   capture centred on 137.5 MHz, and full SigMF metadata. Note which carrier (137.1 or
   137.9 MHz) each satellite actually uses, and update
   `configs/constellations/meteor.yaml`.
2. Run the Meteor front end on it. Compare the measured C/N0 with the assumed link budget,
   and save the tracked Doppler as REAL DATA.
3. During an Orbcomm-rich window, record Orbcomm and Meteor in the same capture. Run the
   Week 7 fusion on the real observations against the surveyed roof position (≥ 30 min GNSS
   log).

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 7`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Meteor QPSK carrier tracking: error and lock against C/N0.](figures/WEEK_07/w7_meteor_tracking.png)

*Meteor QPSK carrier tracking: error and lock against C/N0.*

![Meteor tracking error and tracker σ over time.](figures/WEEK_07/w7_meteor_error_time.png)

*Meteor tracking error and tracker σ over time.*

![Orbcomm-only vs Orbcomm + Meteor (one SDR or two SDRs).](figures/WEEK_07/w7_fusion.png)

*Orbcomm-only vs Orbcomm + Meteor (one SDR or two SDRs).*

![Orbcomm + Meteor (shared LO): RMS error vs filter σ over time.](figures/WEEK_07/w7_error_sigma_fusion.png)

*Orbcomm + Meteor (shared LO): RMS error vs filter σ over time.*

![How many VHF satellites are in view: Meteor fills some Orbcomm gaps.](figures/WEEK_07/w7_visibility.png)

*How many VHF satellites are in view: Meteor fills some Orbcomm gaps.*

<!-- figures:end -->
