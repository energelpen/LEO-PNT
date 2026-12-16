# Week 4: association, initial fix, mirror ambiguity, static Doppler fix

Status:
- **Software and simulation: complete.**
- **Real Orbcomm fix against a GNSS-surveyed position: PENDING HARDWARE** (see the end).

## Built

- `core/obs_io.py`: lossless `Observation` CSV (round-trips time, scale, sigma and meta JSON).
  `leo-pnt process` now writes this format, so `leo-pnt fix` can read it back.
- `association/associate.py`: carrier tracks → satellites.
  - For each track and each TLE satellite, a linear least-squares fit of offset + drift
    (unknown transmitter offset and receiver drift) against the TLE-predicted Doppler at a
    coarse prior position. Satellites visible for less than 80% of the track are excluded.
  - The cost is the RMS of the fit residual. Tracks are matched to satellites with the Hungarian
    algorithm (`scipy.optimize.linear_sum_assignment`). A match is rejected above a gate
    (default 50 Hz). The margin to the second-best satellite is reported.
  - `relabel()` replaces `UNASSOCIATED:<kHz>` with the satellite name and keeps the track id in `meta`.
- `estimation/init.py`: starting points for the non-linear solver.
  - `tca_hypotheses`: the time of closest approach comes from the Doppler-rate extremum, and the
    minimum range from ρ_min = v²/ρ̈. That gives **two** points, one on each side of the ground
    track (the mirror pair), and both are always returned.
  - `grid_search`: a lat/lon grid around the prior. Each satellite's offset and drift are
    projected out at every node, and local minima are kept.
  - `resolve`: a batch LS solve from every hypothesis. Identical solutions (< 1 km apart) are
    merged. The χ² gap between the best and second-best distinct solution decides whether the
    ambiguity is resolved (default Δχ² ≥ 25). An unresolved mirror is **reported, not hidden**.
- `estimation/fix.py` + `leo-pnt fix`: observations CSV → association → hypotheses (grid + TCA)
  → batch LS. The command saves the solution, σ, χ²/dof, the ambiguity status, per-satellite
  residual RMS and every distinct solution. Plots: `doppler_residuals.png`, `grid_cost.png`.
- Front-end fix (`dsp/frontends/orbcomm.py`): a tracker that does not lock within
  `lock_wait_s = 5 s` (for example, started before the satellite rose) is dropped and the
  channel re-acquires. The outputs of every lock attempt are concatenated. Before this change,
  satellites that rose during the recording were never tracked (found in the 15-minute scene below).

## Tests

`tests/test_week4_fix.py`, 8 tests:
- CSV round-trip.
- Hungarian association with random offsets and a prior ≈ 40 km off.
- The gate rejects a track whose satellite has no TLE.
- TCA from a parabola.
- The TCA mirror pair contains the truth.
- A multi-satellite fix is within 5σ and χ²/dof ≈ 1.
- A noisy single pass stays **unresolved** (Δχ² < 25).
- Identical solutions are merged.

Full suite: 92 passed, 1 skipped (network). `ruff check .`, `ruff format --check` and `mypy leo_pnt` (strict) are clean.

## Results (all SIMULATED)

The scene:
- 900 s of synthetic IQ: 5 Orbcomm emitters on a synthetic 25 kHz channel plan, QFH pattern
  from Week 3, the link budget in `configs/link/orbcomm.yaml`.
- Start 2026-12-16T07:02:59.404Z. Receiver at the committed Greenwich test site.
- Prior 51.8°N, 0.4°E (≈ 40 km from the truth). Height 46 m used as the grid height.
- All runs from commit `e43e568`. The IQ file is in `data/synthetic/` (git-ignored).

| Run (`results/2026-12-16_…`) | Satellites | Horizontal error | 1σ E / N / U | χ²/dof | Mirror |
|---|---|---|---|---|---|
| `week04_fix_synthetic_all` | 5 | **1.65 m** (E +0.59, N −1.54, U −0.14) | 1.19 / 3.04 / 3.05 m | 0.10 | 1 distinct solution |
| `week04_fix_synthetic_fm113` | 1 (FM113 only, max el 36°) | **8.54 m** (E +3.02, N −7.99, U −6.37) | 2.73 / 7.17 / 7.06 m | 0.067 | resolved, Δχ² = 4.6×10⁵ |

- Association (`week04_fix_synthetic_all/metrics.json`): all 5 tracks went to the right
  satellite.
  - Fit RMS: 0.08, 0.71, 0.39, 37.6 and 3.7 Hz for FM04, FM20, FM32, FM113 and FM117.
  - The 37.6 Hz is FM113, the highest pass. Its Doppler curve is the most sensitive to the
    40 km prior error, but it is still inside the 50 Hz gate and had no competitor.
  - The smallest margin was 18.4 Hz (FM04).
- Post-fit Doppler residual RMS: 0.008 to 0.018 Hz per satellite.
- **χ²/dof ≈ 0.07–0.10 means the tracker σ is about 3× too pessimistic** on this synthetic data,
  so the 1σ values above are conservative.
  - The Week 3 tracker check agrees: rms/σ = 0.47–0.82 in `week04_process_synthetic`.
  - The noise model is re-calibrated in the Week 5 consistency (NEES/NIS) work.
- Single pass: the mirror solution from the TCA "left" hypothesis was 1 725 km away. Its χ² was
  4.6×10⁵ higher, so the data separate the two sides clearly at this C/N0 and elevation.
  - With 200 Hz noise (test `test_mirror_kept_when_data_cannot_resolve`) both solutions
    remain and the result is reported as unresolved.
- The front end locked on 85–99% of epochs on all 5 channels (`week04_process_synthetic`).

Reproduce:

```
leo-pnt iq synth --out data/synthetic/orbcomm_w4_900s --tle-file tests/fixtures/orbcomm_2026-12-16.tle --start 2026-12-16T06:00:00Z --duration 900 --pattern results/2026-12-16_week03_antenna_qfh_137/pattern
leo-pnt process data/synthetic/orbcomm_w4_900s.sigmf-meta --tle-file tests/fixtures/orbcomm_2026-12-16.tle --truth data/synthetic/orbcomm_w4_900s.truth.json --save week04_process_synthetic
leo-pnt fix results/2026-12-16_week04_process_synthetic/observations.csv --tle-file tests/fixtures/orbcomm_2026-12-16.tle --prior-lat 51.8 --prior-lon 0.4 --prior-h 46 --truth-site configs/site.yaml --save week04_fix_synthetic_all
leo-pnt fix results/2026-12-16_week04_process_synthetic/observations.csv --tle-file tests/fixtures/orbcomm_2026-12-16.tle --prior-lat 51.8 --prior-lon 0.4 --prior-h 46 --sat "ORBCOMM FM113" --truth-site configs/site.yaml --save week04_fix_synthetic_fm113
```

## Limits of this week (honest list)

- The synthetic data use the **same TLEs for truth and for the solver**, so there is no orbit
  error. The real errors will be dominated by TLE error (km along-track) and by the unknown real
  channel plan. Orbit-error states come in Week 6.
- No ionosphere or troposphere. At 137 MHz the ionospheric Doppler term is not negligible,
  especially with the strong evening equatorial scintillation expected at the real site.
  This is Week 6.
- Static receiver, a single front end, no clock random walk (offset + linear drift only).
- **Ephemeris and bit demodulation deferred.** The Orbcomm downlink packet format is not verified
  from a primary source here, and the project is receive-only for user content. Week 4 uses
  TLEs only. An SDPSK demodulator with a BER test can be added once the format is confirmed.

## PENDING HARDWARE (real fix vs GNSS truth)

This continues the Week 3 list (rooftop QFH, LNA/filter, SDR, NTP):

1. Survey the antenna position: log raw GNSS on the roof for **≥ 30 min** (u-blox or phone raw
   logging), then post-process (RTKLIB PPP or a nearby CORS base). Put the result in the
   git-ignored `configs/site.local.yaml` and keep `approximate: false` only if it is surveyed.
2. Record a 15–30 min Orbcomm capture during a pass with max elevation > 30°:
   `leo-pnt capture --dry-run` first, then the real capture. Download a fresh TLE file at
   capture time (CelesTrak `orbcomm` group) and keep it next to the recording.
3. `leo-pnt process <recording> --tle-file <tles> --save week04_process_real`
4. `leo-pnt fix results/<date>_week04_process_real/observations.csv --tle-file <tles> --prior-lat <rough> --prior-lon <rough> --truth-site configs/site.local.yaml --label "REAL DATA" --save week04_fix_real`
5. Expect a km-level error at first (TLE age, ionosphere). That number is the baseline the
   Week 5–6 filters must improve on.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 4`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Grid-search cost around the prior, all 5 satellites.](figures/WEEK_04/w4_grid_cost_all.png)

*Grid-search cost around the prior, all 5 satellites.*

![Grid-search cost from a single pass (FM113).](figures/WEEK_04/w4_grid_cost_fm113.png)

*Grid-search cost from a single pass (FM113).*

![Post-fit Doppler residuals per satellite.](figures/WEEK_04/w4_residuals.png)

*Post-fit Doppler residuals per satellite.*

![Hungarian association of carrier tracks to TLE satellites: fit cost and margin.](figures/WEEK_04/w4_association.png)

*Hungarian association of carrier tracks to TLE satellites: fit cost and margin.*

![Every distinct batch-LS solution and its error: the mirror solution is rejected by χ².](figures/WEEK_04/w4_mirror.png)

*Every distinct batch-LS solution and its error: the mirror solution is rejected by χ².*

<!-- figures:end -->
