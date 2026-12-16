# Week 8: Iridium front end, three-constellation fusion, FDE and protection levels

Status:
- **Software and simulation: complete.**
- **Real Iridium bursts: PENDING HARDWARE** (L-band patch and gr-iridium install, steps at the end).
- **GNSS/LEO spoofing-consistency check (brief Section 16, Week 8 item): not done**, carried to
  Week 10 (multimodal fusion), where GNSS is already a measurement source.

## Built

- `configs/constellations/iridium.yaml` and `tests/fixtures/iridium_2026-12-16.tle`, with
  80 satellites from the CelesTrak `iridium-NEXT` group.
- `dsp/frontends/iridium.py`: wraps the GPL tool gr-iridium as an external program (it is not
  vendored or installed here).
  - `parse_raw_line` reads gr-iridium `RAW:` lines: time, frequency, confidence, level and
    symbol count. **The demodulated bits are dropped on read** and never stored, because
    Iridium bursts carry user traffic (receive-only rule).
  - `assign_channel` resolves which 41.667 kHz Iridium channel a burst came from. The
    Doppler (±38 kHz) is close to the channel spacing, so the TLE-predicted Doppler picks the
    channel. The rest is the measured Doppler.
  - `burst_observation` turns a burst into a Doppler observation for the EKF, and
    `run_extractor` calls `iridium-extractor` on a recording.
- `estimation/integrity.py`:
  - **snapshot WLS RAIM** with a chi-square test, exclusion of the worst w-test and a
    slope-based horizontal protection level (HPL);
  - **innovation FDE** for the EKF: a chi-square test on the normalised innovations, then
    every row of the satellite with the worst w-test is excluded;
  - **EKF HPL**: HPL = max(K_ff·σ_major, max_i slope_i·√λ + K_md·σ_major). Here slope_i is the
    sensitivity of the horizontal state to measurement i, normalised by its innovation σ, and
    λ is the noncentrality giving the chosen P_fa and P_md.
- `estimation/ekf.py`: FDE and HPL in every update. The settings are `fde_p_fa`,
  `fde_max_exclusions`, `pl_p_md` and `pl_p_ff`; HPL and exclusions are saved in the history.
- `sim/`: fault injection on a chosen satellite's Doppler (step bias or ramp in a time window),
  plus integrity metrics: detection/exclusion rate, false exclusions, HPL, the
  misleading-information rate (error > HPL) and the peak error in the fault window.
- Seven new scenarios: `ekf_v2_om_fde_*`, `ekf_v2_om_nofde_step`, `ekf_v2_om_2h` and
  `ekf_v2_three_const_2h`.
- Week 8 figure set in `leo-pnt report`.

## Tests

`tests/test_week8_integrity.py`, 7 tests:
- the RAW parser keeps metadata and drops the bits;
- channel assignment with the predicted Doppler;
- noncentrality values;
- WLS RAIM excludes a faulty pseudorange;
- WLS RAIM false-alarm rate on fault-free data is near P_fa, and HPL bounds the error;
- innovation FDE excludes a lone faulty satellite;
- the scenarios load.

Full suite: 117 passed, 1 skipped (network). `ruff check .`, `ruff format --check` and `mypy leo_pnt` (strict) are clean.

## Results (all SIMULATED)

All runs: commit `570ffed` (clean). Truth errors are the same as in Week 6 variant d (TLE
orbit errors, ionosphere, random-walk oscillator). EKF v2 has orbit states and
`iono_scale`. Static receiver at the Greenwich test site, start 2026-12-16 06:00 UTC.

### Integrity: Orbcomm + Meteor, 6 h, 50 runs each

FDE: P_fa = 10⁻³ per test, at most 1 exclusion per epoch. Protection level: P_md = 10⁻³,
P_ff = 10⁻⁷. Faults are injected on one satellite's Doppler only.

| Run | Fault | Fault epochs excluded | Runs with a detection | False exclusions (fault-free epochs) | Peak horizontal error in fault window, mean / p95 | Final horizontal error, mean / RMS | NEES/n |
|---|---|---|---|---|---|---|---|
| `week08_ekf_v2_om_fde_nofault` | none | n/a | n/a | 0.11% | n/a | 277 / 305 m | 0.97 |
| `week08_ekf_v2_om_fde_step` | FM113 +5 Hz, mid-pass, 290 s | **53.4%** | 100% (first detection at fault onset, median) | 0.42% | **1001 / 1559 m** | 277 / 304 m | 1.10 |
| `week08_ekf_v2_om_nofde_step` | same, FDE off | n/a | n/a | n/a | 1185 / 2014 m | 286 / 313 m | 1.20 |
| `week08_ekf_v2_om_fde_step_wholepass` | FM113 +5 Hz from rise, 600 s | 0.03% | 2% | 0.44% | 993 / 1643 m | 278 / 305 m | 1.24 |
| `week08_ekf_v2_om_fde_ramp` | FM112 ramp 0.005 Hz/s, 600 s | 0.83% | 40% (median delay 500 s) | 0.13% | 1165 / 1817 m | 375 / 418 m | **2.41** |

Fault window = fault start to fault end + 1800 s. The 5 Hz step is about 11 m/s of range rate
at 137 MHz, 10 times the measurement σ.

Protection level, every run with FDE on:
- median HPL 2.65 km, 95th percentile 4.79 km, median at the end of the 6 h 1.35 km;
- **misleading-information rate 0** (no epoch with horizontal error > HPL), including the
  fault epochs;
- median HPL/error ratio 3.8 to 4.7: the bound is conservative.

What this shows:
- **A fault that starts mid-pass is caught.** It was detected in every run, at the first
  faulty epoch in the median run, and about half of the faulty epochs were excluded. FDE cuts
  the peak error in the fault window by 16% (mean) and 23% (p95), and the cost is 0.42%
  false exclusions.
- **A fault present from the start of a pass is not caught (2% of runs).**
  - At the first epoch of a pass the predicted Doppler σ is about 4 Hz: the TLE orbit errors,
    the satellite frequency offset and the drift states are not yet observed.
  - The filter then absorbs the 5 Hz bias into that satellite's frequency-offset and orbit
    states.
  - The position damage is the same as for the detected step. This is a known limit of
    innovation testing with per-satellite nuisance states.
- **A slow ramp is not caught in time.** It was detected in 40% of runs, after a median of
  500 s, and NEES/n rises to 2.41. The innovation test only sees the change from one epoch to
  the next.
- The protection level is a per-update bound. It does not bound an error that a slow fault
  builds up over many updates. **Solution-separation** (one sub-filter per excluded
  satellite) would cover that, and is follow-up work.

### Three-constellation fusion: 2 h, 10 runs each

Iridium is on its own L-band front end (`lband0`), with its own clock state. The per-burst
Doppler σ of **10 Hz (1.85 m/s) is an ASSUMPTION** until gr-iridium's frequency accuracy is
measured on real data.

| Run | Satellites | Final horizontal error, mean / RMS / p95 | Filter horizontal σ (E, N) | NEES/n |
|---|---|---|---|---|
| `week08_ekf_v2_om_2h` (Orbcomm + Meteor) | 16 | 682 / 739 / 1149 m | 555, 670 m | 1.03 |
| `week08_ekf_v2_three_const_2h` (+ Iridium) | 96 | **188 / 216 / 358 m** | 90, 247 m | 0.97 |

- Adding Iridium cuts the horizontal RMS after 2 h by **71%** (739 → 216 m), and the filter
  stays consistent (NEES/n 0.97).
- The remaining error is mostly north-south (σ_N 247 m against σ_E 90 m).
  - Iridium's near-polar orbits move roughly north-south over a mid-latitude site.
  - For a Doppler fix, the receiver's position along a satellite's track is set by the
    timing of the Doppler curve. That timing cannot be told apart from an along-track error
    in the TLE, which the orbit states are estimating at the same time.
  - The across-track (east-west) position comes from the shape of the Doppler curve, which
    orbit errors affect much less.
- With VHF only, the 2 h case is much worse than the 6 h case (739 against 305 m RMS),
  because only a few VHF passes fit in 2 h. Iridium removes most of that dependence on time.
- Cost: 721 epochs and 1895 observations, with a 79-block state (orbit states for every
  satellite seen). This is about 4 min per run here, hence 10 runs, not 50.

## Not done this week (honest list)

- **Real Iridium data.** gr-iridium is not installed: it is a GNU Radio out-of-tree module,
  and installing it needs your approval. The parser is tested only on lines written to match
  gr-iridium's documented `RAW:` format.
- GNSS/LEO consistency checks for spoofing/jamming detection (brief Section 16): moved to
  Week 10.
- Solution-separation protection levels: follow-up.
- The three-constellation run uses one assumed Iridium carrier (1621.25 MHz) for all bursts.
  Real bursts come on many channels, which `assign_channel` handles.

## PENDING HARDWARE

1. **L-band RHCP patch for Iridium** (1616–1626.5 MHz).
   - The openEMS design study is in progress: the RHCP sense is now correct, with about
     5 dBi at zenith and S11 below −15 dB across the band.
   - The axial ratio is still being tuned to under 3 dB. Mill the patch only after the final
     openEMS result is recorded in `docs/ANTENNAS.md`.
2. **Install gr-iridium** (GNU Radio 3.10 + gr-iridium, for example in WSL Ubuntu or radioconda). Ask me first;
   I will not install it without your OK.
3. **First Iridium recording.**
   - Equipment: the patch on the rooftop with a clear sky view, an L-band LNA with a
     1616–1626.5 MHz filter, and an RTL-SDR tuned to 1622 MHz at 2.4 MS/s. Record 10 min.
   - Process it with `iridium-extractor -D 4 file.sigmf-data > bursts.bits`.
   - Run `leo-pnt` on the `RAW:` lines with a same-day TLE (bits are dropped on read).
   - This measures the real burst frequency accuracy and replaces the 10 Hz assumption.
4. **Timestamps**: the PC must be NTP-disciplined (or use the GNSS-disciplined time from
   task 6 of the overall list) so the burst time tags are within about 1 ms.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 8`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Integrity runs: fault effect, detection/exclusion and protection levels.](figures/WEEK_08/w8_integrity.png)

*Integrity runs: fault effect, detection/exclusion and protection levels.*

![Adding Iridium to Orbcomm + Meteor (2 h, same truth error model).](figures/WEEK_08/w8_three_const.png)

*Adding Iridium to Orbcomm + Meteor (2 h, same truth error model).*

![Orbcomm + Meteor + Iridium: RMS error vs filter σ over time.](figures/WEEK_08/w8_error_sigma_three_const.png)

*Orbcomm + Meteor + Iridium: RMS error vs filter σ over time.*

![Iridium NEXT keeps several satellites in view between VHF passes.](figures/WEEK_08/w8_visibility.png)

*Iridium NEXT keeps several satellites in view between VHF passes.*

<!-- figures:end -->
