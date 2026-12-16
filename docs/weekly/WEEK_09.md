# Week 9: constellation trade study, dedicated LEO-PNT design, Walker vs Orekit

Status:
- **Trade study and Orekit verification: complete** (simulation only; there is no hardware for this week).
- The full tables are in [docs/CONSTELLATION_TRADE.md](../CONSTELLATION_TRADE.md), generated from the saved run.
- The Iridium patch was tuned in openEMS this week too (see the Iridium patch section below).

## Built

- `analysis/tradeoff.py`: coverage statistics on an area-weighted latitude/longitude grid.
  For each point and epoch it computes:
  - the number of satellites in view;
  - **PDOP** for a range fix;
  - instantaneous **Doppler-DOP** for a static receiver. Each satellite gives a row
    `[-(v - (v·u)u)/ρ, 1]`: the sensitivity of range rate to receiver position, plus a clock
    drift column.

  It also has a Pareto filter, the slant range at a given elevation, and C/N0 at the
  elevation mask.
- `analysis/trade_study.py` and `leo-pnt trade`. The study runs in three steps:
  1. the existing constellations (24 h);
  2. 60 dedicated designs: altitude {800, 1000, 1100, 1200, 1300 km} × inclined 55° shell
     {120, 144, 168, 180} × polar 87° shell {0, 48, 60};
  3. 7-day runs of the finalists, with J2 precession of both shells.

  It also checks the relative phasing F of the baseline. `docs/CONSTELLATION_TRADE.md` is
  written from the saved metrics (`leo-pnt trade --doc-from <run>` re-renders it).
- `orbits/orekit_prop.py` and `leo-pnt orekit-check`: Orekit numerical propagation (10×10
  gravity field). The mean Walker elements are converted to osculating with Brouwer-Lyddane,
  and the result is compared with our Walker propagator in radial / in-track / cross-track.
  - Orekit is optional (`pip install -e .[orekit]`). It is pure pip: orekit-jpype, plus jdk4py
    as a bundled Java runtime.
  - The data archive goes in the git-ignored `data/orekit/`.
- Week 9 figure set in `leo-pnt report`.

## Tests

`tests/test_week9_trade.py`, 7 tests:
- grid area weights and the latitude limit;
- slant range at zenith and at the horizon;
- the Pareto filter;
- PDOP for a hand-built 4-satellite geometry equals the textbook value;
- GPS from the TLE fixture gives sane coverage and PDOP;
- a polar shell fills the polar gap of a 55° shell;
- Walker stays within 50 km of Orekit over 1 day. This test is skipped if Orekit or its data
  are missing.

Full suite: 124 passed, 1 skipped (network). `ruff check .`, `ruff format --check` and `mypy leo_pnt` (strict) are clean.

## Results (all SIMULATED)

### Existing signals of opportunity (`results/2026-12-16_week09_trade_study`, commit `c26843a`)

Setup: 24 h at 300 s, 5° grid, 10° mask, global, TLE fixtures from 2026-12-16.

| Constellation | Satellites | Mean in view | ≥1 in view | ≥4 in view |
|---|---|---|---|---|
| Orbcomm | 14 | 0.34 | 28.0% | 0% |
| Meteor N2-3/N2-4 | 2 | 0.06 | 5.5% | 0% |
| Iridium NEXT | 80 | 2.10 | 99.7% | 11.5% |
| Orbcomm + Meteor + Iridium | 96 | 2.50 | 99.8% | 17.8% |
| GPS (reference) | 32 | 9.58 | 100% | 100% |

- The VHF signals give a satellite in view less than a third of the time, so they can only
  work with filtering across passes (Weeks 5–8).
- **Iridium is the only open constellation with a satellite almost always in view.** That is
  why adding it cut the Week 8 error after 2 h from 739 to 216 m RMS.
- None of the existing open constellations gives a snapshot fix.

### Dedicated LEO-PNT constellation

Screening setup: 6 h at 300 s on a 6° grid.

What the 60 designs show:
- **A single 55° shell always leaves the poles uncovered** (minimum in view 0, at every
  altitude and size). Adding a near-polar shell removes the gap.
- **Higher is better per satellite.** At 216 satellites (55×168 + 87×48), ≥6 in view rises
  from 56.9% at 800 km to 97.6% at 1200 km and 99.5% at 1300 km.

7-day finalists (4° grid, 900 s):

| Design | Satellites | Minimum in view | ≥4 | ≥6 | PDOP median / 95% | Doppler-DOP median / 95% [m per m/s] |
|---|---|---|---|---|---|---|
| **LEO-PNT-216**: 55×168 + 87×48 @ 1200 km | 216 | 3 | 99.975% | 97.22% | 2.15 / 3.93 | 534 / 1192 |
| **LEO-PNT-240**: 55×180 + 87×60 @ 1200 km | 240 | 4 | 100% | 99.03% | 1.99 / 4.67 | 476 / 970 |
| 55×168 + 87×48 @ 1300 km | 216 | 4 | 100% | **99.39%** | 1.98 / 3.31 | 522 / 1034 |
| 55×144 + 87×48 @ 1300 km | 192 | 2 | 99.963% | 96.54% | 2.08 / 4.51 | 522 / 1230 |

Within |lat| ≤ 70° the numbers are within 0.3 percentage points of the global ones.

What the finalists show:
- **The brief's seed analysis holds up.** At 1200 km, 216 satellites give ≥4 in view
  99.975% of the time and ≥6 97.2%. 240 satellites give ≥6 99.0%.
- **Going up to 1300 km gets the 240-satellite availability from 216 satellites.** It gives
  ≥6 99.4%, minimum 4 in view and the best PDOP95 (3.31). The cost is a harsher radiation
  environment, closer to the inner Van Allen belt, and a longer natural deorbit time.
  - My recommendation: keep LEO-PNT-216 at 1200 km as the baseline, and carry the 1300 km
    variant as the alternative if the radiation-tolerant parts budget allows it.
- **Phasing F = 1 is the right choice for the baseline.** PDOP95 is 3.92 with F = 1, against
  7.36 with F = 0, 4.34 with F = 3 and 5.35 with F = 5, at the screening resolution.
- **LEO Doppler geometry is about 20 times stronger than GPS Doppler geometry.** The median
  Doppler-DOP is about 500 m per m/s for the dedicated constellation and about 9900 m per m/s
  for GPS. LEO satellites are close and fast, so their Doppler changes much more with
  receiver position.
- **Link budget**: C/N0 at the 10° mask is 50.5 dB-Hz at 1200 km. This uses an assumed
  15 dBW EIRP at 1575.42 MHz and a 0 dBi receive antenna, so the margin over a 35 dB-Hz
  tracking threshold is 15.5 dB. Every 100 km of altitude costs 0.5–0.65 dB.

### Walker vs Orekit (`results/2026-12-16_week09_walker_vs_orekit`, commit `c26843a`)

Setup: 7 days at 1800 s, 3 satellites per shell. The reference is Orekit numerical
propagation with a 10×10 gravity field (no drag, solar pressure or third bodies).

| Shell | Satellite | RMS radial / in-track / cross-track [km] | After 1 h | After 1 day | Max over 7 days | In-track drift |
|---|---|---|---|---|---|---|
| 55°:168/12/1 | P00-00 | 6.1 / 21.9 / 2.9 | 14.9 km | 10.6 km | 47.7 km | −4.28 km/day |
| | P05-13 | 5.9 / 21.0 / 1.8 | 14.6 km | 9.9 km | 47.3 km | +4.56 km/day |
| | P11-13 | 6.0 / 12.0 / 2.4 | 14.8 km | 9.0 km | 19.2 km | +0.02 km/day |
| 87°:48/6/1 | P00-00 | 8.5 / 17.7 / 2.7 | 19.1 km | 8.8 km | 36.8 km | −2.67 km/day |
| | P02-07 | 7.2 / 11.4 / 2.3 | 17.4 km | 4.8 km | 19.1 km | −0.08 km/day |
| | P05-07 | 7.7 / 14.0 / 2.4 | 18.4 km | 6.2 km | 26.4 km | −1.31 km/day |

- About 6–8 km radial RMS from the start is the short-period J2 oscillation, which a
  mean-element model leaves out by design.
- The in-track drift (up to 4.6 km/day) comes from small mean-motion differences, including
  the effect of tesseral gravity harmonics.
- 48 km is about 0.4° of orbital arc, seen from Earth's centre. That shifts the whole pattern
  very slightly, so it is small for coverage and DOP statistics, which is what Walker is used
  for. Seen from a receiver it can be up to about 2° (48 km at a 1200 km range), so a single
  satellite's position is not accurate.
- Precise orbits, such as a simulated broadcast ephemeris, must come from Orekit (or real
  TLE/ephemeris) and not from `walker.py`.

## Iridium patch (openEMS, tuned this week)

Exploratory openEMS sweeps on this PC, in scratch runs and not saved in `results/`. They used
a looser energy end criterion (10⁻⁴) to run faster:
- The Week 3 cavity-model dimensions produced **left-hand** CP with this feed position. The
  truncated corners must be on the other diagonal for RHCP. With that fixed, the zenith
  RHCP gain is about 5 dBi.
- The axial ratio needed a smaller corner cut (3.5 mm) and side (48.2 mm) than the cavity
  model gave, and the match needed the feed 12 mm from the patch edge. These values are now
  in `configs/antennas/openems_patch_iridium.yaml`.
- One run of that design with the full 10⁻⁵ criterion gave a different axial ratio:
  **1.05 dB at 1621.25 MHz, and 2.9 / 3.2 dB at the band edges**. The sweeps had said under
  2.4 dB. So the 10⁻⁴ sweeps were not fully converged for the axial ratio. That run was
  thrown away because its dirty flag was wrong (fixed in `patch_fdtd.py`).
- In the sweeps, ±0.1 mm on the side or ±0.05 on εr pushed the worst in-band axial ratio to
  3.5–7.7 dB: the design is sensitive to manufacturing.
- **The saved, converged nominal and tolerance runs, and the build files, are part of the
  full antenna set** (all antennas, requested today). They are being run now and will be
  reported in `docs/ANTENNAS.md` with Week 10. No antenna number from this week's scratch
  sweeps is used anywhere else.

## Not done this week (honest list)

- **NSGA-II with `pymoo`** (brief Section 9). pymoo is not installed, and installing it needs
  your approval. I searched an exhaustive grid of 60 designs and kept the Pareto-optimal ones
  over (satellites, availability ≥4, availability ≥6, PDOP95, Doppler-DOP95, link margin).
  Inclinations (55°/87°), planes (12/6) and phasing were fixed in the grid; only the
  baseline's F was checked.
- **Resolution.** The brief asks for 7 days at 30 s on a 1–2° grid. I used 7 days at 900 s
  on a 4° grid for the finalists, and 6 h at 300 s on a 6° grid for screening, because of
  compute time on this PC. The resolution used is saved with the results.
- **End-to-end EKF comparison**: SoP vs dedicated vs both, ± IMU, ± Starlink. This needs the
  dedicated signal's pseudorange measurements and the IMU model, so it moves to Week 10
  (multimodal fusion and holdover).
- Starlink/OneWeb and Globalstar are not in the trade (no TLE fixtures yet).
- Radiation dose and deorbit lifetime are described qualitatively, not computed.

## PENDING HARDWARE

None for the trade study. For the Iridium patch, see Week 8's list and `docs/ANTENNAS.md`.

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 9`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Signals of opportunity: satellites in view and availability (GPS as a reference).](figures/WEEK_09/w9_sop.png)

*Signals of opportunity: satellites in view and availability (GPS as a reference).*

![Design screening: availability and PDOP against satellite count.](figures/WEEK_09/w9_designs.png)

*Design screening: availability and PDOP against satellite count.*

![Finalist constellations over 7 days.](figures/WEEK_09/w9_finalists.png)

*Finalist constellations over 7 days.*

![Walker vs Orekit: tens of km (< 0.4° of orbital arc) over 7 days.](figures/WEEK_09/w9_orekit.png)

*Walker vs Orekit: tens of km (< 0.4° of orbital arc) over 7 days.*

<!-- figures:end -->
