# Week 3: SDR I/O, synthetic IQ, Orbcomm front end, carrier tracking, antenna EM designs

Status:
- **Software and simulation: complete.**
- **Real Orbcomm recording: PENDING HARDWARE** (see the end).

## Built

- `sim/iq_sim.py`: chunked complex-baseband generator with exact truth phase.
  - Modulations: tone, BPSK, Orbcomm-like SDPSK (±90° per bit, RRC pulses through a polyphase
    `upfirdn`), QPSK, and burst.
  - C/N0-scaled AWGN, optional S4/σφ scintillation, and a noise-free mode for mixing emitters.
- `dsp/acquisition.py`: FFT acquisition of `x**n` (n = 4 for SDPSK) inside a Doppler window.
  - Optional de-chirp by the predicted Doppler rate, with parabolic peak interpolation.
  - Week 3 finding: without the de-chirp, a 1 s block smears the 4th-power tone. A rate search
    or a TLE rate hint is required.
- `dsp/tracking.py`: Kalman carrier tracker on the n-th power.
  - State: phase, frequency and frequency rate; Joseph-form update; white-jerk process noise.
  - NWPR C/N0 estimate and lock detector.
  - `retune()` keeps the frequency output absolute when the channel NCO moves.
  - The filter covariance is the "tracking-loop theory" used for the acceptance test.
- `dsp/frontends/orbcomm.py`: Orbcomm front end.
  - Wideband detection: Welch PSD bumps above the floor.
  - Stateful two-stage FIR channeliser to 19.2 kHz (4 samples per symbol), whose NCO follows
    the tracked carrier.
  - 4th-power acquisition around the TLE-predicted Doppler (or a rate-grid search when no
    prediction exists), then tracking.
  - Output: `Observation` objects (DOPPLER, DOPPLER_RATE) at 1 Hz.
    - `sat_id = UNASSOCIATED:<channel kHz>` until Week 4 association.
    - `carrier_hz` = the channel reference.
    - Only locked epochs are emitted.
  - Receive-only: only the carrier is measured, and nothing is demodulated.
- `sdr/sigmf_io.py`: SigMF 1.2 cf32 recordings.
  - Streaming write with SHA-512; memory-mapped chunked read.
  - Metadata: UTC start, time uncertainty and time source, `leo_pnt:` extension fields.
  - Validated with the `sigmf` library in the tests.
- `sdr/capture.py`: `Source` protocol with four sources:
  - `RtlSdrSource` (pyrtlsdr) and `SoapySource`, imported lazily and not needed for the tests;
  - `SyntheticSource`: several emitters, one noise floor, time-varying C/N0;
  - `SigMFSource` (replay).
  - `record()` writes SigMF.
- `sdr/scheduler.py`: pass-driven capture jobs. Passes are padded, overlapping or close passes
  merged, and low passes filtered.
- `antennas/` (brief Sec 15, 16.5):
  - `wire.py`: NEC2 via PyNEC. V-dipole, turnstile and QFH builders; auto-design of the V-dipole
    and QFH; impedance/S11 sweep; RHCP/LHCP pattern over a lossy roof; efficiency.
  - `patch.py`: analytic corner-truncated RHCP patch.
  - `patterns.py`: pattern tables (npz/json/csv) and interpolation by polarization.
  - `runner.py`: runs one antenna config and writes its outputs.
  - Results: `docs/ANTENNAS.md`.
- `channel/link_budget.py`: C/N0 from EIRP, FSPL, simulated pattern and T_sys, plus a
  pass-integrated antenna comparison. Config: `configs/link/orbcomm.yaml`; **its EIRP is
  assumed**.
- `sim/iq_scenario.py`: synthetic Orbcomm scenes from real TLE geometry.
  - Light-time Doppler; C/N0 from the link budget with the simulated QFH pattern.
  - Synthetic channel plan.
- CLI: `leo-pnt antenna sim|compare`, `leo-pnt iq synth`, `leo-pnt process`,
  `leo-pnt capture [--dry-run]`.
- Configs: `configs/antennas/*.yaml` (5 antennas), `configs/link/orbcomm.yaml`.

## Acceptance criteria (measured)

| Criterion | Result | Source |
|---|---|---|
| SigMF recordings with full metadata | Write, read, SHA-512 and library validation pass; the start time round-trips to < 1 µs | `tests/test_week3_sdr.py` |
| Synthetic IQ with known truth | Tone phase matches truth to < 1e-3 rad; the measured noise level gives C/N0 within 0.1 dB of the set value | `tests/test_week3_dsp.py` |
| Tracked Doppler error consistent with tracking-loop theory | See the two tables below | see below |
| Passes detected and captured | Dry-run plan: 12 h, 17 jobs, 145 GB as cf32. The real capture is **PENDING HARDWARE**. | `leo-pnt capture --dry-run --tle-file tests/fixtures/orbcomm_2026-12-16.tle --start 2026-12-16T06:00:00Z --hours 12` |
| Antenna EM simulations feed the link budget (Sec 16.5) | QFH +2.4 dB, turnstile +0.9 dB, V-dipole −2.2 dB vs isotropic RHCP (mean C/N0, el > 10°) | `docs/ANTENNAS.md` |

Tracked Doppler error, unit tests (**SIMULATED**; RMS error / mean KF σ must lie within
[0.3, 1.5], with no lock loss):
- tone at 40 dB-Hz and at 35 dB-Hz;
- Orbcomm-like SDPSK at 55 dB-Hz through the 4th power.

Tracked Doppler error, end to end (**SIMULATED**).
- Setup: real TLE geometry, a pass over the Greenwich test site, 240 s from
  2026-12-16T07:08:29Z, 153.6 kHz.
- Path: SigMF file → `leo-pnt process` with TLE-predicted Doppler windows.
- Error is measured against the truth received frequency.

| Run | Satellite | Truth C/N0 (dB-Hz) | Lock | RMS Doppler error | Mean KF σ | RMS / σ |
|---|---|---|---|---|---|---|
| nominal EIRP | FM113 | 74.4–78.4 | 100% | 0.0095 Hz | 0.0162 Hz | 0.59 |
| nominal EIRP | FM117 | 58.3–70.3 | 100% | 0.0039 Hz | 0.0165 Hz | 0.23 |
| EIRP −30 dB | FM113 | 44.4–48.4 | 100% | 0.0263 Hz | 0.0324 Hz | 0.81 |
| EIRP −30 dB | FM117 | 39.2–40.3 | never locked → **0 observations emitted** | — | — | — |

Sources: `results/2026-12-16_week03_orbcomm_synthetic_eirp0/` and `..._eirpm30/` (each with
`observations.csv`). The IQ files are in the git-ignored `data/synthetic/`; rebuild them with
`leo-pnt iq synth`.

Reading these numbers:

- The KF σ is **conservative** (RMS/σ < 1). Its measurement noise comes from the NWPR C/N0 of the
  4th-power tone. In the nominal run, pulse-shaping self-noise held that tone at about 37 dB-Hz
  (median of the `observations.csv` column: 37.0 and 36.8 dB-Hz) while the true C/N0 was
  58–78 dB-Hz. The reported `cn0_dbhz` of observations is in that 4th-power domain; the
  `observations.csv` column header says so.
- In this setup the SDPSK 4th-power threshold lies between about 40 and 44 dB-Hz.
- At 40 dB-Hz the acquisition crossed its threshold (13.7 dB vs 13.0), but the lock detector
  never declared lock. No false observations reached the output.

Tests: 84 passed, 1 skipped (opt-in network). `ruff check .` and `ruff format --check` are clean;
`mypy --strict` is clean (51 files).

## Known limits / next

- A carrier phase observable is not emitted yet. After a retune the phase is relative to the
  NCO, and a phase-continuous output comes with Week 5.
- Chunk edges of the PSK generator restart the pulse filter: a small transient per 0.25 s chunk.
- Raw captures as cf32 are 4× larger than the RTL-SDR's 8-bit samples. Add ci8/ci16 storage
  before long campaigns.
- Equatorial site: strong evening scintillation is expected (the generator has S4/σφ). Its
  effect on the 4th-power threshold is scheduled with the Week 6 ionosphere work.

## PENDING HARDWARE: steps for you

1. **Survey the antenna position** before any real-data accuracy is reported. Log a GNSS
   receiver on the roof for at least 30 min (u-blox raw/RINEX preferred) and send me the file.
   Your local site file stays git-ignored.
2. **Build the QFH** with the dimensions in `docs/ANTENNAS.md`:
   - loops 2.366 m and 2.210 m;
   - diameters 0.314 m and 0.294 m;
   - heights 0.714 m and 0.667 m;
   - 6 mm tube, RHCP winding as in `wire.qfh`.
   Optionally also build the 0.504 m-arm V-dipole as the baseline.
3. **Measure S11** of each antenna with a NanoVNA:
   - sweep 120–155 MHz, calibrated at the end of the feed cable;
   - save Touchstone `.s1p` files to `data/antennas/<name>_<date>.s1p`.
   I will compare them with `s11.csv`.
4. **Mount** the antenna about 1.5 m above the roof with clear sky. Add an LNA (ideally with a
   137 MHz band-pass filter). The SDR can be an RTL-SDR v3/v4 or any SoapySDR device. Note the
   receiver's ppm correction.
5. **Host clock:** run NTP (or a GNSS-disciplined clock) on the capture PC.
6. **Record passes:** run `pip install pyrtlsdr` on the capture PC, then
   `leo-pnt capture -c orbcomm --site configs/site.local.yaml --hours 12` (passes above 20°,
   1.2288 MS/s). Recordings go to `data/recordings/`, which is git-ignored. Tell me when the
   first ones exist, and I will run `leo-pnt process` on them.
7. **openEMS (approval needed):** reply "yes, install openEMS" before I download and install it
   for the patch FDTD check. Patch milling waits for that check.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 3`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![vdipole_137: EM-simulated S11, pattern cuts and axial ratio.](figures/WEEK_03/w3_antenna_vdipole_137.png)

*vdipole_137: EM-simulated S11, pattern cuts and axial ratio.*

![qfh_137: EM-simulated S11, pattern cuts and axial ratio.](figures/WEEK_03/w3_antenna_qfh_137.png)

*qfh_137: EM-simulated S11, pattern cuts and axial ratio.*

![turnstile_137: EM-simulated S11, pattern cuts and axial ratio.](figures/WEEK_03/w3_antenna_turnstile_137.png)

*turnstile_137: EM-simulated S11, pattern cuts and axial ratio.*

![patch_iridium_fr4: EM-simulated S11, pattern cuts and axial ratio.](figures/WEEK_03/w3_antenna_patch_iridium_fr4.png)

*patch_iridium_fr4: EM-simulated S11, pattern cuts and axial ratio.*

![patch_iridium_ro4003c: EM-simulated S11, pattern cuts and axial ratio.](figures/WEEK_03/w3_antenna_patch_iridium_ro4003c.png)

*patch_iridium_ro4003c: EM-simulated S11, pattern cuts and axial ratio.*

![RHCP gain vs elevation of the three VHF antennas.](figures/WEEK_03/w3_elevation_cuts.png)

*RHCP gain vs elevation of the three VHF antennas.*

![Simulated S11 of every antenna design against its band.](figures/WEEK_03/w3_s11.png)

*Simulated S11 of every antenna design against its band.*

![Carrier tracking on synthetic IQ: tracked vs true Doppler and the error (the weak channel at -30 dB never locked).](figures/WEEK_03/w3_tracking.png)

*Carrier tracking on synthetic IQ: tracked vs true Doppler and the error (the weak channel at -30 dB never locked).*

![Spectrogram of the synthetic recording the front end was tested on.](figures/WEEK_03/w3_spectrogram.png)

*Spectrogram of the synthetic recording the front end was tested on.*

<!-- figures:end -->
