# LEO-PNT: Build Brief for Claude Code

**Project:** SDR-based satellite navigation receiver for LEO applications, using LEO signals of opportunity (SoP), plus a proposed dedicated LEO-PNT constellation.
**Repository:** `energelpen/LEO-PNT`
**Context:** 12-week industry / CubeSat-oriented internship. Fully open-source toolchain (no MATLAB).
**How to use this file:** Read it fully before writing code. Implement it milestone by milestone (Section 12). Stop at the end of each milestone, run the tests and demo, write the weekly report, and summarize to the user before continuing.

---

## 0. Ground rules for Claude Code

1. **Audit before building.** The repo already exists. First, read everything in it and write `docs/AUDIT.md`: what exists, what works, what is reusable, and what conflicts with this brief. Integrate with existing code; do not delete or rewrite existing work without asking the user first.
2. **Never fabricate results.** Every accuracy number, plot, or table in docs must come from code that was actually run, saved under `results/` with the config and git commit that produced it. Label every result **SIMULATED** or **REAL DATA**.
3. **Reuse existing open-source tools** (Section 4) instead of reinventing them. Wrap GPL tools as external processes rather than copying their code; check licenses before vendoring anything.
4. **Python 3.11+**, `pyproject.toml`, `uv` (or pip), `ruff`, `mypy --strict` on core packages, `pytest`, `hypothesis`, `pre-commit`, GitHub Actions CI.
5. **Units and frames are explicit everywhere.** SI units internally (m, s, Hz, rad). Every position/velocity carries its frame (TEME, GCRS/ECI, ITRS/ECEF, ENU, RIC) and every timestamp its scale (UTC, TAI, GPS, TT). Use typed dataclasses, not bare arrays, at module boundaries.
6. **Every module ships with tests**, and every milestone ships with a runnable demo command (`leo-pnt ...`) and a short `docs/weekly/WEEK_XX.md`.
7. **Small, reviewable commits**, one per logical change, with a clear message. Never commit raw IQ recordings or large data; use `data/` (git-ignored) plus a `data/README.md` describing how to fetch or record it.
8. **Legal and ethical:** receive-only. Use only carrier, timing, Doppler and public ephemeris/telemetry. Never decode, store or publish the content of user communications (e.g. Iridium voice/messages, Orbcomm subscriber messages). Add this to the README.
9. When something in this brief is out of date or wrong (a satellite retired, a library changed its API), say so, fix it in the config, and note it in the weekly report. Satellite counts and frequencies below must be re-verified and stored in config with a `source` and `verified_on` date.

---

## 1. Goal and definition of "multimodal"

Build a receiver and simulation framework that determines position, velocity and time (PVT) from LEO satellites when GNSS is weak, jammed, spoofed or absent, and that can evaluate a new dedicated LEO-PNT constellation.

"Multimodal" in this project means fusing across four independent axes. Each one must exist as a pluggable interface:

| Axis | Modes to support |
|---|---|
| **Constellations / bands** | Orbcomm (VHF), Meteor-M (VHF), Iridium NEXT (L-band), Globalstar (S-band), Starlink/OneWeb (Ku-band, experimental), proposed dedicated LEO-PNT constellation (simulated), plus any constellation defined in YAML |
| **Observables** | Doppler (pseudorange rate), Doppler rate, integrated carrier phase (delta-range), pseudorange/TOA (dedicated constellation; Iridium/Starlink frame timing, experimental), TDOA between receivers |
| **Sensors** | SDR RF front ends, IMU (accel + gyro), barometer, GNSS receiver (raw pseudorange/Doppler/phase tightly coupled, PVT loosely coupled, calibration then holdover; see Section 16), known-height / DEM constraint, wheel speed or zero-velocity updates (optional) |
| **Data sources** | Live SDR, recorded IQ (SigMF), synthetic IQ, simulated measurements, external ephemeris files (CCSDS OEM, CSV, `.mat` from other tools) |

The core estimator must not care where a measurement came from: every source produces the same `Observation` objects (Section 5).

---

## 2. Target satellites (verify all numbers; store in `configs/constellations/*.yaml`)

| Constellation | Band / downlink | Approx. size | Access | Front end | Main observables | Role |
|---|---|---|---|---|---|---|
| **Orbcomm OG2** | VHF 137–138 MHz | ~12 OG2 operational (verify) | Open carrier; downlink also carries satellite ephemeris packets | RTL-SDR + V-dipole/QFH | Doppler, Doppler rate, carrier phase | **First prototype** |
| **Meteor-M N2-3 / N2-4** | VHF 137.1 / 137.9 MHz (LRPT, QPSK) | 2–3 | Open | Same as Orbcomm | Doppler (carrier recovery from QPSK) | Extra VHF measurements, same hardware |
| **Iridium NEXT** | L-band 1616–1626.5 MHz (simplex/ring-alert near 1626 MHz) | 66 active | Open bursts (never store content) | RTL-SDR + L-band patch | Burst Doppler, frame timing | **Second constellation** |
| **Globalstar** | S-band 2483.5–2500 MHz | ~48 | Open carrier | HackRF/PlutoSDR/LimeSDR + S-band antenna | Doppler | Optional |
| **Starlink** | Ku-band 10.7–12.7 GHz | Thousands | Signal structure partly published by researchers; pilot tones have weakened since 2023 | Universal Ku LNB (with or without dish) + wideband SDR | Doppler, TOA via predictable frame elements | **Stretch / experimental** |
| **OneWeb** | Ku-band | Hundreds | As Starlink | As Starlink | Doppler | Stretch |
| **NOAA POES (15/18/19)** | — | Decommissioned 2025 | — | — | — | **Exclude** (many old tutorials still reference them) |
| **Iridium PNT, Xona Pulsar, ESA Celeste** | — | — | Closed, commercial or demonstration signals | — | — | **Simulate only** with a generic dedicated-PNT signal model; never claim real reception |
| **Proposed LEO-PNT constellation (ours)** | Simulated L-band or C-band RNSS-style signal | ~216–240 (Section 9) | Our design | Simulated | Pseudorange + Doppler with broadcast ephemeris/clock | Design study and comparison baseline |

Approximate maximum Doppler for a LEO pass (line-of-sight velocity ~7 km/s): ~3 kHz at 137 MHz, ~38 kHz at 1.6 GHz, ~58 kHz at 2.49 GHz, ~270 kHz at 11.7 GHz. Acquisition search windows must come from TLE-predicted Doppler plus margin for oscillator offsets, never from a blind full search.

---

## 3. Repository architecture

Adapt names to whatever already exists in the repo (see `docs/AUDIT.md`), but keep this separation of concerns:

```
leo_pnt/
  core/
    time.py            # time scales, conversions (via skyfield/astropy), GPS week/TOW helpers
    frames.py          # TEME/GCRS/ITRS/ENU/RIC conversions, light-time & Earth-rotation helpers
    constants.py       # WGS-84, c, omega_E, mu, J2 ...
    types.py           # Observation, SatState, ReceiverState, Ephemeris, PassInfo (dataclasses)
    config.py          # pydantic models for all YAML configs
  orbits/
    tle.py             # CelesTrak/Space-Track fetch + on-disk cache with epoch/age tracking
    sgp4_prop.py       # SGP4 via sgp4/skyfield, vectorised over satellites and times
    numerical.py       # Orekit (orekit-jpype) numerical propagator wrapper: J2..Jn, drag, SRP
    walker.py          # Walker-delta / Walker-star / multi-shell generator (our constellation designer)
    ephemeris_io.py    # CCSDS OEM read/write, CSV, .mat (scipy.io / h5py) import, SP3-like export
    broadcast.py       # decoded broadcast ephemerides (e.g. Orbcomm packets) -> SatState
    interpolate.py     # Lagrange / Hermite interpolation of tabulated ephemerides
  channel/
    geometry.py        # range, range-rate, elevation/azimuth, visibility, pass prediction
    doppler.py         # Doppler and Doppler-rate models (with light-time, Earth rotation)
    pathloss.py        # free-space path loss, antenna patterns, polarization loss
    atmosphere.py      # ITU-Rpy: gaseous, rain, cloud, tropospheric scintillation (GHz links)
    ionosphere.py      # PyIRI + IGS IONEX TEC maps: delay, range-rate error, Faraday rotation
    troposphere.py     # Saastamoinen/Niell-style delay + mapping (pseudorange users)
    scintillation.py   # amplitude/phase scintillation model for VHF/L-band (stochastic)
    link_budget.py     # EIRP -> C/N0 per satellite/epoch, combining all of the above
  sim/
    scenario.py        # scenario definition: constellations, receiver trajectory, time span
    receiver_traj.py   # static, ground vehicle, UAV, LEO-to-LEO (CubeSat) trajectories
    clocks.py          # oscillator models from Allan parameters (TCXO, OCXO, CSAC, cheap LNB LO)
    imu_sim.py         # IMU/baro/GNSS error models for multimodal tests
    measurement_sim.py # truth -> Observation streams (Doppler, phase, pseudorange, ...)
    iq_sim.py          # truth -> synthetic complex baseband IQ (BPSK/SDPSK/QPSK/tones/bursts)
    monte_carlo.py     # parallel Monte Carlo runner, seeds, result aggregation
  sdr/
    capture.py         # pyrtlsdr / SoapySDR capture, scheduled by predicted passes
    sigmf_io.py        # SigMF read/write with capture metadata (freq, rate, gain, start time, location)
    scheduler.py       # pass-driven recording daemon (e.g. Raspberry Pi unattended)
  dsp/
    acquisition.py     # FFT-based carrier/Doppler acquisition, windowed by TLE prediction
    tracking.py        # FLL-assisted PLL and Kalman carrier tracker; outputs f, fdot, phase, C/N0
    frontends/
      orbcomm.py       # wraps/ports reference decoders for carrier + ephemeris packets
      meteor.py        # QPSK carrier recovery (4th-power or Costas) for Doppler only
      iridium.py       # drives gr-iridium as an external process, parses burst frequency/time
      globalstar.py    # carrier tracking (optional)
      starlink.py      # tones and/or predictable-frame-element correlation (experimental)
  association/
    sat_id.py          # match tracked signals to satellites (Doppler-curve fitting + Hungarian assignment; decoded IDs when available)
  estimation/
    models.py          # measurement functions + Jacobians (Section 6)
    batch_ls.py        # Gauss-Newton / Levenberg-Marquardt for static positioning (multi-pass)
    ekf.py             # error-state EKF with dynamic state augmentation (Section 7)
    smoother.py        # RTS smoother for post-processing
    integrity.py       # chi-square innovation gating, robust (Huber) weights, FDE, protection levels
    observability.py   # Fisher information / CRLB, observability Gramian, Doppler-DOP
    init.py            # initial position: Doppler zero-crossing + slope method, grid search, ambiguity handling
  analysis/
    dop.py             # range-DOP and Doppler-DOP
    coverage.py        # visibility, availability, revisit, gap statistics
    tradeoff.py        # SoP constellation scoring and dedicated-constellation optimization (pymoo)
    plots.py           # standard figure set (skyplots, Doppler curves, error CDFs, DOP maps)
  antennas/
    wire.py            # NEC2 wire models: dipole, V-dipole, turnstile, QFH (Section 15)
    patch.py           # openEMS patch models (L-band, S-band, C-band)
    patterns.py        # pattern tables -> gain(el, az, f, pol) for link budgets
  sensors/
    gnss.py            # RINEX/UBX/NMEA readers, GNSS broadcast ephemeris, tight GNSS+LEO observations (Section 16)
  apps/
    cli.py             # typer CLI (Section 11)
configs/
  constellations/*.yaml   # one file per constellation (freq, band, signal, observables, noise, ephemeris source, source + verified_on)
  receivers/*.yaml        # hardware profiles (SDR, oscillator Allan params, antenna, LNB)
  scenarios/*.yaml        # simulation scenarios
  filters/*.yaml          # EKF tuning profiles
  antennas/*.yaml         # antenna geometries and materials
tests/  notebooks/  docs/  results/  data/ (git-ignored)
```

---

## 4. Open-source toolchain (MATLAB is not used)

| Need | Primary tool | Notes |
|---|---|---|
| TLE/SGP4 propagation, frames, pass prediction | `sgp4`, `skyfield` | Vectorise over satellites |
| High-fidelity numerical propagation, orbit determination, CCSDS OEM | `orekit-jpype` (pip; needs Java 11+ or `jdk4py`) | Used for truth orbits in simulation and to quantify SGP4/TLE error |
| Alternative astrodynamics (optional) | `tudatpy` (conda), `hapsira` (maintained poliastro fork; do **not** use archived `poliastro`) | Cross-validation only |
| Mission-analysis validation (optional) | NASA GMAT | Cross-check selected scenarios |
| Atmospheric attenuation (GHz links) | `itur` (ITU-Rpy: P.618, P.676, P.840, P.835 ...) | For Ku, S, L and C-band links; negligible at 137 MHz |
| Spectrum / P.676 cross-check (optional) | `pycraf` | |
| Ionosphere | `PyIRI` + IGS IONEX global TEC maps | Dominant error at VHF: range-rate error scales with 1/f², so ~140x larger at 137 MHz than at 1.6 GHz |
| Frames / geodesy | `astropy`, `pymap3d` | |
| SDR | `pyrtlsdr`, `SoapySDR`, GNU Radio 3.10 (optional) | |
| Recording format | `sigmf` | |
| Iridium burst demod | `gr-iridium` (external process, GPL) | Parse only frequency/time/ID fields needed for navigation |
| Meteor LRPT (optional) | SatDump | Only to confirm reception; we need the carrier, not images |
| Orbcomm reference decoders | `fbieberly/ORBCOMM-receiver`, `sam210723/orbcomm-rx` | Study or wrap; check licenses before copying code |
| Optimization | `scipy.optimize`, `pymoo` (NSGA-II) | Constellation design |
| Antenna EM simulation | NEC2 (`PyNEC`/`necpp`/`nec2c`), `openEMS` + CSXCAD, `scikit-rf` | See Section 15 |
| GNSS data | `georinex`, `pyubx2`, `pynmea2`, RTKLIB (external, reference solver) | See Section 16 |
| Plots | `matplotlib`, `plotly`, `cartopy` | Optional CZML export for Cesium |
| Legacy compatibility | GNU Octave, `scipy.io.loadmat`, `h5py` | Only if someone hands us `.m` scripts or `.mat` files |

---

## 5. Core data model

```python
@dataclass(frozen=True)
class Observation:
    t_rx: TimeTag            # receiver timestamp + time scale + uncertainty
    sat_id: str              # e.g. "ORBCOMM-FM109", NORAD id in metadata
    constellation: str
    kind: ObsKind            # DOPPLER, DOPPLER_RATE, CARRIER_PHASE, PSEUDORANGE, TDOA, ...
    value: float             # SI units (Hz, Hz/s, cycles, m, s)
    sigma: float             # 1-sigma from tracking loop / C/N0 model
    carrier_hz: float
    frontend_id: str         # which RF chain (for per-front-end LO/clock states)
    cn0_dbhz: float | None
    meta: Mapping[str, Any]  # elevation, lock time, decoded fields ...
```

Additional dataclasses: `SatState` (pos/vel/frame/time/covariance/source), `Ephemeris` (callable returning `SatState` at any time, with error model), `ReceiverState`, `PassInfo`, `ImuSample`, `BaroSample`, `GnssFix`.

---

## 6. Measurement models (implement with analytic Jacobians and test them against finite differences)

Notation: receiver position/velocity `r_r, v_r` (ECEF); satellite `r_s, v_s` evaluated at transmit time `t_tx = t_rx - rho/c`, rotated into the ECEF frame at `t_rx` (Earth-rotation/Sagnac correction). `rho = |r_s - r_r|`, `u = (r_s - r_r)/rho`, `v_rel = v_s - v_r`.

**Pseudorange rate** (m/s):

`rho_dot = u · v_rel + c·(dtdot_r - dtdot_s) + I_dot + T_dot + eps`

**Doppler** (Hz): `f_D = -(f_c / c) · rho_dot` (fix one sign convention, document it, and unit-test it against a satellite approaching (positive Doppler) and receding (negative Doppler)).

**Jacobians:**
- `d(rho_dot)/d(r_r) = -(v_rel - (u·v_rel) u) / rho`
- `d(rho_dot)/d(v_r) = -u`
- `d(rho_dot)/d(r_s) = +(v_rel - (u·v_rel) u) / rho`, `d(rho_dot)/d(v_s) = +u` (map into RIC for orbit-error states)

**Doppler rate** (Hz/s): differentiate the above; include it when the tracker provides it (strong cross-track information).

**Carrier phase / delta-range:** integrated Doppler between epochs; use as a precise relative measurement with a per-arc ambiguity state.

**Pseudorange** (dedicated constellation, m): `rho + c·(dt_r - dt_s) + I + T + eps`, where `I` has the opposite sign for code vs carrier.

**Ionosphere:** first-order group delay `I = 40.3·STEC / f²`; range-rate error `I_dot = 40.3·dSTEC/dt / f²`. Get STEC from PyIRI or IONEX plus a mapping function, and model the residual as a Gauss-Markov state. At 137 MHz this term is large and must be in the model.

**Troposphere:** model only (zenith delay + mapping function); negligible for Doppler, relevant for pseudorange.

**Front-end local oscillators:** a cheap Ku-band LNB's LO error (times 9.75/10.6 GHz) can be very large and drifts with temperature. Model it as a separate frequency-offset state per RF chain, not as part of the receiver clock.

---

## 7. EKF design (orbit and clock errors inside the filter)

Use an **error-state EKF with dynamic state augmentation**: satellite-specific states are added when a satellite is first tracked and marginalized out when it sets.

### 7.1 State vector

| Block | States | Model |
|---|---|---|
| Receiver kinematics | `r (3), v (3)` (static mode: `r` only, tiny process noise) | Constant velocity, or INS-driven when an IMU is present |
| Receiver clock | `dt_r` (only when pseudorange/TOA is used), `dtdot_r` (fractional frequency), optional `dtddot_r` | Two- or three-state clock model with process noise from Allan parameters (`h0`, `h-2`) per oscillator profile |
| Per-front-end LO | `df_LO,k` for each RF chain | Random walk; tight prior after calibration |
| Per-satellite clock | `df_s,j` (transmitter frequency offset), optional drift | Random walk; prior from config, learned during calibration runs |
| Per-satellite orbit error | `dr_RIC,j (3), dv_RIC,j (3)` | Clohessy-Wiltshire (Hill) linear dynamics + first-order Gauss-Markov forcing; prior covariance from a **TLE-age model** (in-track error grows fastest; calibrate the model by comparing SGP4 against Orekit numerical truth or decoded broadcast ephemeris) |
| Per-satellite ionosphere residual | `dI_j` (or `dSTEC_j`) | Gauss-Markov, time constant ~minutes |
| Per-arc carrier ambiguity | `N_j` | Constant per continuous lock |
| IMU (multimodal) | `dθ (3), b_a (3), b_g (3)` (+ scale factors optional) | Standard error-state INS in ECEF |
| Barometer | `b_baro` | Random walk |

Provide a **reduced orbit-error option** (radial + in-track position + in-track velocity) and document the observability trade-off between the full and reduced models.

### 7.2 Filter mechanics

- Sequential scalar updates with Joseph-form covariance update; enforce symmetry and positive definiteness.
- Innovation gating with a chi-square NIS test (configurable, e.g. 99.9%); Huber robust re-weighting; fault detection and exclusion (residual-based and solution-separation); protection levels as an output.
- Process-noise and initial-covariance tuning stored in `configs/filters/*.yaml`.
- RTS smoother for post-processed solutions; batch least squares (`scipy.optimize.least_squares`) for static multi-pass solutions; both must be compared against the EKF in the weekly reports.
- **Consistency checks are mandatory:** Monte Carlo (100+ runs) NEES and NIS tests with 95% bounds, plotted and saved.
- **Initialization:** for a single Doppler pass, use the time of Doppler zero-crossing (time of closest approach gives along-track position) and the slope at zero-crossing (gives cross-track distance). The left/right-of-ground-track mirror ambiguity is real: keep both hypotheses until a second satellite, an altitude constraint or a later pass resolves it.
- **Observability report:** CRLB vs achieved error, and which states are (un)observable for 1, 2 and 3+ simultaneous satellites, static vs moving receiver.

### 7.3 Modes

1. **Standalone SoP:** receiver estimates everything.
2. **GNSS-calibrated holdover (key multimodal story):** while GNSS is available, use it to calibrate the receiver clock, LO offsets, satellite frequency offsets and orbit errors. Then simulate GNSS denial and show how long accuracy holds using LEO SoP (plus IMU).
3. **Differential / base-station:** a fixed receiver at a surveyed position estimates satellite orbit and clock errors and streams corrections; the rover applies them. Report the gain over standalone.
4. **Dedicated LEO-PNT:** broadcast ephemeris and clock, with pseudorange + Doppler. Same filter, different measurement set.
5. **LEO-to-LEO (CubeSat receiver):** receiver on orbit; replace receiver dynamics with an orbital dynamics model (J2 + drag) for the CubeSat use case.

---

## 8. Signal-of-opportunity processing chain

1. **Pass prediction** from TLEs (cache with epoch and age) gives a schedule of recordings per constellation.
2. **Capture** IQ to SigMF with full metadata (centre frequency, sample rate, gain, start time from NTP/GNSS, antenna, location).
3. **Acquisition** with an FFT search in a window around the predicted Doppler (plus oscillator-offset margin).
4. **Tracking:** an FLL-assisted PLL (or Kalman carrier tracker) outputs frequency, frequency rate, phase and C/N0 at a fixed rate (e.g. 10 Hz), with lock indicators. For QPSK (Meteor), use 4th-power or Costas carrier recovery. For bursts (Iridium), use per-burst frequency estimates.
5. **Association:** fit each measured Doppler curve against the TLE predictions of every visible satellite (allowing a constant offset and drift) and assign with the Hungarian algorithm. Use decoded IDs when available (Orbcomm packets, Iridium frames).
6. **Observation output**, then into the estimator.
7. **Synthetic IQ tests:** `sim/iq_sim.py` must generate IQ with known truth (Doppler profile, C/N0, oscillator offsets, scintillation) so the whole chain can be tested end to end without hardware: truth → IQ → tracked Doppler → position, with error consistent with the CRLB.

---

## 9. Constellation analysis and the proposed dedicated LEO-PNT constellation

### 9.1 Which existing constellations are best?

Build `analysis/tradeoff.py` to score each SoP constellation and combination on:
- visibility (mean/min satellites above 10° and 15° masks), availability of ≥1/≥2/≥4 satellites, and gap statistics;
- **range-DOP and Doppler-DOP** (Doppler geometry differs from range geometry; implement both);
- link budget / C/N0 using `channel/` (FSPL, ITU-Rpy for GHz links, ionosphere and scintillation for VHF/L-band);
- ephemeris quality (TLE age, broadcast ephemeris availability);
- signal openness, hardware cost and complexity, and legal constraints;
- simulated positioning error (Monte Carlo) per combination.

Output a weighted score table, a Pareto plot (accuracy vs hardware cost), and a recommended staged combination, all written to `docs/CONSTELLATION_TRADE.md`. Results must be re-generated from code, not typed in.

### 9.2 Proposed dedicated LEO-PNT constellation

Design a dedicated LEO-PNT constellation that broadcasts precise ephemeris and clock (like GNSS, but from LEO). Use our own `orbits/walker.py` and verify against Orekit propagation.

**Seed analysis (already run; coarse, must be redone properly).** Two-body circular orbits, spherical Earth, 10° mask, 6 h at 60 s steps, 5°×20° latitude/longitude grid weighted by area, phasing F=1 not optimized:

| Candidate | Sats | Mean visible | Min visible | ≥4 sats | ≥6 sats | PDOP median | PDOP 95% |
|---|---|---|---|---|---|---|---|
| 53°:240/12/1 @ 1000 km | 240 | 8.5 | 0 | 94.3% | 89.7% | 2.26 | >20 (polar gaps) |
| 87°:240/12/1 @ 1000 km (polar only) | 240 | 8.4 | 4 | 100% | 73.4% | 4.09 | 26.4 |
| 55°×180 + 87°×60 @ 1000 km | 240 | 8.5 | 3 | 99.86% | 90.8% | 2.46 | 8.71 |
| 55°×180 + 87°×60 @ 1100 km | 240 | 9.4 | 3 | 99.99% | 96.4% | 2.18 | 5.92 |
| **55°×180 + 87°×60 @ 1200 km** | **240** | **10.4** | **4** | **100%** | **99.5%** | **1.99** | **4.78** |
| **55°×168 + 87°×48 @ 1200 km** | **216** | **9.3** | **3** | **~100%** | **97.6%** | **2.16** | **4.04** |
| 55°×144 + 87°×48 @ 1200 km | 192 | 8.3 | 3 | 99.75% | 92.2% | 2.27 | 5.74 |
| 55°×120 + 87°×48 @ 1200 km | 168 | 7.3 | 2 | 97.71% | 81.7% | 2.88 | 8.58 |
| 55°×216 + 87°×72 @ 800 km | 288 | 7.8 | 2 | 99.2% | 83.9% | 2.90 | 13.8 |

Takeaways to verify: a single inclined shell leaves polar gaps; polar-only geometry is poor at low latitudes; a **hybrid inclined + near-polar Walker at ~1100–1200 km** gives the best coverage per satellite.

**Baseline proposal to carry forward ("LEO-PNT-216"):**
- Shell A: Walker-delta 55°: 168/12/F, 1200 km (12 planes × 14 satellites)
- Shell B: Walker-delta 87°: 48/6/F, 1200 km (6 planes × 8 satellites), RAAN and phase offset from shell A
- **Upgrade option "LEO-PNT-240"** (55°×180 + 87°×60) if ≥6 visible satellites are required ≥99% of the time for integrity/FDE.
- Payload assumptions (parameters, not claims): RNSS-style spread-spectrum signal in either an L-band or C-band (5010–5030 MHz) option; pilot + data channels; broadcast ephemeris and clock refreshed frequently; onboard clock options OCXO / chip-scale atomic clock (CSAC) disciplined by onboard GNSS when available; received power set by an EIRP parameter and computed by `channel/link_budget.py`.

**Required design study (Week 9):**
- Search altitude {800, 900, ..., 1300 km}, inclinations, total T, planes P, phasing F, and hybrid shells with `pymoo` (NSGA-II).
- Objectives: minimize satellite count; maximize ≥4 and ≥6 availability for |lat| ≤ 70° and global; minimize PDOP95 and Doppler-DOP95; maximize worst-case link margin at 10° elevation.
- Constraints and qualitative factors to report: radiation environment increases toward the inner Van Allen belt at higher altitudes, deorbit/debris lifetime (lower is better), launch count (planes), Doppler range seen by receivers.
- Use J2 secular RAAN drift (shells at different inclinations precess at different rates, so relative geometry changes over days); simulate at least 7 days at 30 s steps with a 1°–2° grid.
- End-to-end comparison: the same EKF on (a) SoP-only (Orbcomm+Meteor+Iridium), (b) SoP + Starlink, (c) dedicated LEO-PNT-216, (d) dedicated + SoP, (e) each with and without IMU. Report horizontal/vertical error CDFs, time to first fix, convergence time and holdover performance.

---

## 10. Extra-accuracy techniques (each must appear in an ablation table with measured gain)

1. Multi-constellation, multi-band geometry (more satellites, better Doppler-DOP).
2. Orbit-error states in the EKF (TLE error absorbed instead of biasing position).
3. Broadcast ephemeris where available (Orbcomm packets) instead of TLEs.
4. Satellite and receiver frequency-offset states; LO states per front end; Allan-based clock tuning.
5. Ionospheric correction (PyIRI/IONEX) plus residual state; essential at VHF.
6. Doppler-rate and carrier-phase (delta-range) observables.
7. Multi-pass / multi-epoch accumulation for static users; RTS smoothing.
8. Differential corrections from a base station.
9. Altitude constraint (barometer or DEM) for ground users.
10. IMU tight coupling for moving users; zero-velocity updates when stationary.
11. Robust estimation and FDE (reject multipath, false locks, wrong associations).
12. GNSS-calibrated holdover.
13. Tight GNSS+LEO fusion and GNSS-derived ionosphere correction (Section 16).
14. Simulated antenna patterns and polarization loss in the link budget instead of isotropic assumptions (Section 15).

---

## 11. CLI and outputs

```
leo-pnt tle update                         # fetch + cache TLEs for configured constellations
leo-pnt passes --site configs/site.yaml    # predict passes, Doppler and elevation
leo-pnt capture --constellation orbcomm    # schedule/record passes to SigMF
leo-pnt process data/rec.sigmf-meta        # acquisition, tracking, association -> observations.parquet
leo-pnt solve observations.parquet --filter ekf|batch|rts
leo-pnt sim --scenario configs/scenarios/static_sop.yaml --runs 200
leo-pnt trade sop                          # SoP constellation scoring
leo-pnt trade design                       # dedicated constellation optimization
leo-pnt antenna sim configs/antennas/qfh_137.yaml   # EM simulation of an antenna
leo-pnt report --week 6                    # regenerate all figures/tables for a weekly report
```

All results go to `results/<date>_<name>/` with `config.yaml`, `metrics.json`, figures, and the git commit hash.

---

## 12. 12-week milestone plan (implement in this order; each week ends with tests green + demo + report)

| Week | Build | Acceptance criteria (must be measured) |
|---|---|---|
| **1** | Repo audit (`docs/AUDIT.md`), scaffolding, CI, `core/` (time, frames, types, config), TLE fetch/cache, SGP4 propagation, pass prediction | Frames/time unit tests pass; propagated positions match Skyfield reference to <1 m; `leo-pnt passes` prints correct passes for a test site |
| **2** | `channel/geometry.py`, `doppler.py`, measurement simulator, static batch LS solver, Monte Carlo runner, Walker generator, `ephemeris_io.py` (OEM/CSV/.mat) | Simulated static Orbcomm-only scenario recovers truth; error is consistent with CRLB; Jacobians pass finite-difference tests |
| **3** | SDR capture + SigMF, pass scheduler, synthetic IQ generator, acquisition + FLL/PLL tracking, Orbcomm front end | Synthetic IQ → tracked Doppler error within tracking-loop theory; first real Orbcomm pass recorded and tracked |
| **4** | Satellite association, Orbcomm ephemeris packet decoding (reuse reference decoders), first real static fix | Real-data position error vs phone/GNSS ground truth reported (plus residual plots); mirror ambiguity handled |
| **5** | EKF v1 (receiver kinematics + clock + per-satellite frequency offset), NIS gating, RTS smoother | NEES/NIS consistent in Monte Carlo; EKF vs batch vs RTS compared on sim and real data |
| **6** | EKF v2: orbit-error states (RIC/Hill, TLE-age prior), ionosphere (PyIRI/IONEX) + residual states, Orekit truth orbits in sim | Ablation table: gain from orbit states and iono correction on sim and real data |
| **7** | Meteor-M front end, multi-constellation fusion, per-front-end LO states | Orbcomm+Meteor fusion vs Orbcomm-only error comparison |
| **8** | Iridium via gr-iridium, three-constellation fusion, FDE + protection levels | Three-constellation results; FDE catches injected faults in sim |
| **9** | `analysis/` SoP trade study + Doppler-DOP; dedicated constellation design optimization; LEO-PNT-216 baseline vs alternatives with J2, 7 days | `docs/CONSTELLATION_TRADE.md` generated from code; Pareto front; recommended design |
| **10** | Multimodal: IMU/baro/GNSS sims, GNSS-calibrated holdover, moving receiver, differential base-station mode; dedicated constellation end-to-end sim; link budgets with ITU-Rpy | Holdover curves; comparison table of modes (a)–(e) in Section 9.2 |
| **11** | Starlink experimental front end (stretch) or hardening; extended real-data campaign (many passes, different times of day); LEO-to-LEO CubeSat scenario | Robustness statistics over the campaign; CubeSat receiver sim results |
| **12** | Final report, docs, demo notebook, `leo-pnt report --all` regenerates every figure, cleanup | Fresh clone + one command reproduces all results; README quick-start works |

---

## 13. Hardware profile (put in `configs/receivers/`)

- RTL-SDR Blog V4 (TCXO; verify ppm spec) + 137 MHz V-dipole or QFH antenna, outdoor with clear sky view.
- L-band active patch antenna for Iridium (1616–1626.5 MHz) with bias-tee power.
- Optional: universal Ku LNB (+ small dish) and a wider-bandwidth SDR for Starlink/OneWeb; HackRF/PlutoSDR/LimeSDR + S-band antenna for Globalstar.
- Ground truth: GNSS receiver (or phone GNSS) for position; NTP/GNSS time for capture timestamps; optional GPSDO to characterize oscillators.
- Optional: Raspberry Pi for unattended pass recording.

---

## 14. Documentation to produce

`README.md` (quick-start, hardware, legal note), `docs/AUDIT.md`, `docs/ARCHITECTURE.md`, `docs/ANTENNAS.md`, `docs/GNSS_FUSION.md`, `docs/MEASUREMENT_MODELS.md`, `docs/EKF_DESIGN.md`, `docs/CONSTELLATION_TRADE.md`, `docs/weekly/WEEK_01.md` … `WEEK_12.md`, `docs/FINAL_REPORT.md` (structured as an internship/thesis report: background, literature, system design, simulation results, real-data results, constellation proposal, conclusions, future work).

---

## 15. Antenna design and physical (EM) simulation

Every antenna we use gets a physical design, an EM simulation, and (where built) a measurement. The simulated pattern feeds `channel/pathloss.py` and `link_budget.py` instead of an assumed isotropic or textbook gain.

### 15.1 Antennas in scope

| Band | Use | Antenna types to design and compare |
|---|---|---|
| VHF 137–138 MHz | Orbcomm, Meteor-M | V-dipole (120° half-dipole tilt), turnstile/crossed dipole, quadrifilar helix (QFH) |
| L1/L2/L5 GNSS (1176–1610 MHz) | GNSS fusion and ground truth | Commercial active patch as reference; optional stacked dual-band patch |
| L-band 1616–1626.5 MHz | Iridium | RHCP microstrip patch (single feed with truncated corners, or dual feed with hybrid), optional QFH |
| S-band 2483.5–2500 MHz | Globalstar (optional) | RHCP/LHCP patch matching the downlink polarization (verify) |
| C-band 5010–5030 MHz | Proposed LEO-PNT signal option | Patch / small array (simulation only) |
| Ku-band 10.7–12.7 GHz | Starlink/OneWeb (stretch) | Off-the-shelf LNB + dish; model only (feed + reflector gain approximation) |

### 15.2 Open-source tools (verify current status and licence before use)

| Need | Tool | Notes |
|---|---|---|
| Wire antennas (dipoles, V-dipole, turnstile, QFH) | NEC2 via `PyNEC` / `necpp`, or `nec2c` as an external process | Method of moments; fast; good for wire geometries |
| Patches, feeds, ground planes, finite substrates | `openEMS` (FDTD) + `CSXCAD` Python interface | GPL: run as a tool, do not vendor its code |
| Parameter sweeps and optimization | `scipy.optimize`, `pymoo` | Optimize dimensions for S11, axial ratio, gain at low elevation |
| S-parameters, matching networks, baluns | `scikit-rf` | Import VNA Touchstone files for measured-vs-simulated comparison |
| Geometry export for building | `gmsh` / DXF / STL export | Printable QFH jigs, patch outlines |

### 15.3 Required outputs per antenna

- Geometry as code (parameterized), in `leo_pnt/antennas/` with configs in `configs/antennas/*.yaml` (dimensions, substrate εr and loss tangent, ground plane size, `source`, `verified_on`).
- Simulated S11 / VSWR and bandwidth, input impedance, radiation pattern (gain vs elevation/azimuth), RHCP/LHCP gain and axial ratio vs elevation, efficiency.
- Pattern exported as a table that `channel/pathloss.py` loads (gain(el, az, f, polarization)); polarization mismatch loss computed from the satellite's transmit polarization.
- Sensitivity analysis: tolerance of the design to build errors (±1 mm, substrate εr spread) and to nearby ground/mast.
- Phase-centre offset and variation vs elevation for the GNSS/L-band patches (needed for carrier-phase use), stored in an ANTEX-like table.
- If built: measured S11 with a NanoVNA (Touchstone file in `data/`, metadata in git) compared against simulation, labelled REAL DATA. Never claim measured performance without a saved measurement.
- Link-budget impact: re-run C/N0 predictions with the simulated pattern versus an isotropic assumption, and report the change.
- `leo-pnt antenna sim configs/antennas/qfh_137.yaml` produces all of the above under `results/`.

### 15.4 Design guidance (starting points to verify by simulation)

- VHF: QFH gives near-hemispherical RHCP coverage and better low-elevation gain than a V-dipole; the V-dipole is the cheap baseline. Compare both on pass-integrated C/N0, not just peak gain.
- L-band: Iridium is RHCP; GNSS patches are RHCP too. A shared wideband or stacked patch covering GNSS L1 and Iridium (1575–1626 MHz) is worth evaluating, with a filter/diplexer study so Iridium and GNSS do not desensitize each other.
- Ground plane size strongly affects low-elevation gain and multipath rejection; simulate it explicitly.

---

## 16. Combining LEO with existing GNSS

GNSS is not only ground truth: it is a measurement source in the same filter. The goal is the best combined solution when GNSS is healthy, degraded, jammed or spoofed.

### 16.1 Integration levels (implement in this order and compare)

1. **Loose:** GNSS PVT fixes (from a u-blox or phone receiver) as position/velocity observations in the EKF. Simple; used for calibration and holdover.
2. **Tight:** raw GNSS pseudorange, Doppler and carrier phase (RINEX or u-blox UBX `RXM-RAWX`) as `Observation` objects alongside LEO Doppler/pseudorange. One receiver clock per time system (GPS, Galileo, BeiDou, GLONASS inter-system biases as states). This works with fewer than 4 GNSS satellites, which is exactly the degraded case where LEO helps.
3. **Optional, deep/ultra-tight (stretch, simulation only):** LEO-aided GNSS tracking loops; mention but do not build unless time allows.

### 16.2 What each side contributes

- GNSS: precise ephemeris (broadcast, or IGS precise products for post-processing), absolute timing, strong range geometry from MEO.
- LEO: fast-changing geometry (fast convergence for carrier-phase methods), much higher received power for jamming resistance, an independent signal path for spoofing detection, availability when GNSS is denied.
- Combined DOP: compute range-DOP and Doppler-DOP for GNSS-only, LEO-only and combined, per scenario.

### 16.3 Required capabilities

- `sensors/gnss.py` (or `dsp/frontends/gnss.py`): read RINEX 3 obs/nav (`georinex`), UBX raw (`pyubx2`), NMEA (`pynmea2`); broadcast ephemeris to `SatState` for GPS/Galileo/BeiDou/GLONASS. RTKLIB (`rnx2rtkp`, BSD-2) may be wrapped as an external reference solver for cross-checking.
- Ionosphere: use GNSS dual-frequency measurements (or Klobuchar/NeQuick broadcast models) to estimate TEC, then apply it to LEO VHF/L-band links. This ties GNSS directly into LEO accuracy.
- Time: GNSS-disciplined time tags for SDR captures; GNSS-derived receiver clock and LO calibration (Mode 2, GNSS-calibrated holdover).
- **Integrity and spoofing detection:** consistency checks between GNSS and LEO solutions (solution separation, innovation tests), flagging GNSS spoofing/jamming and automatically down-weighting the affected source.
- Scenarios in `configs/scenarios/`: open sky, urban canyon (few GNSS sats), jamming (GNSS C/N0 drop / loss), spoofing (consistent false GNSS), with Monte Carlo results.

### 16.4 Comparison to report

Same EKF, same trajectory: (a) GNSS-only, (b) LEO-only, (c) loose GNSS+LEO, (d) tight GNSS+LEO, each in open-sky, urban-canyon, jammed and spoofed cases. Report horizontal/vertical error CDFs, convergence time, availability, and spoofing detection rate / time-to-alarm. All results from saved runs, labelled SIMULATED or REAL DATA.

### 16.5 Milestone placement

- Week 2: GNSS RINEX/UBX readers and broadcast-ephemeris `SatState`; GNSS in the measurement simulator.
- Week 3: antenna EM simulations for VHF (V-dipole, QFH) and L-band patch; patterns loaded by `link_budget.py`.
- Week 4: real GNSS raw logging alongside the first real Orbcomm fix.
- Week 5–6: tight GNSS+LEO in EKF v1/v2; GNSS-derived TEC applied to LEO links.
- Week 8: GNSS/LEO consistency-based spoofing and jamming detection alongside FDE.
- Week 10: full GNSS+LEO comparison table (16.4) and antenna measurement-vs-simulation report if built.
