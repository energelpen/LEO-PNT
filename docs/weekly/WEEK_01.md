# Week 1: audit, scaffolding, core, TLE/SGP4, pass prediction

Status: **complete** (all Week 1 acceptance criteria met in software; no hardware needed).

## Built

- `docs/AUDIT.md`: the GitHub repo was empty, so there was nothing to integrate or conflict with.
- Brief and CLAUDE.md extended at the user's request: Section 15 (antenna EM design and
  simulation) and Section 16 (GNSS+LEO fusion). Week 1 leaves room for them: `leo_pnt/antennas/`,
  `leo_pnt/sensors/`, `configs/antennas/` placeholders (no antenna or GNSS code yet).
- Scaffolding: `pyproject.toml` (Python ≥ 3.11, `leo-pnt` typer entry point), ruff, mypy
  `--strict` on `leo_pnt`, pytest + hypothesis, pre-commit, GitHub Actions CI (3.11 and 3.12,
  offline), `.gitignore` with `data/` ignored, `data/README.md`, README with the receive-only note.
- `leo_pnt/core`: `constants.py` (WGS-84, c, ω_E, μ, J2), `time.py` (`TimeTag` with explicit
  UTC/TAI/GPS/TT scale, leap seconds, GPS week/TOW, `UtcGrid`), `frames.py` (TEME↔ITRS via
  GMST-82, GCRS↔ITRS and TEME→GCRS via Skyfield, geodetic↔ECEF, ENU, az/el, RIC),
  `types.py` (frozen `Observation`, `SatState`, `ReceiverState`, `PassInfo`,
  `GeodeticPosition`; every vector carries its `Frame`), `config.py` (pydantic models that
  require `sources` and `verified_on`).
- `configs/constellations/orbcomm.yaml` with sources, `verified_on: 2026-12-16`, and an
  explicit `unverified` list.
- `leo_pnt/orbits/tle.py`: TLE parser with checksums, CelesTrak GP fetch, on-disk cache
  (`data/tle/`, metadata with fetch time and SHA-256, 2 h reuse), TLE epoch-age tracking.
- `leo_pnt/orbits/sgp4_prop.py`: vectorised SGP4 (`SatrecArray`) over satellites × times, TEME
  and ITRS outputs, `SatState` builder.
- `leo_pnt/channel/geometry.py`: look angles, range rate, pass prediction (coarse vectorised
  scan, bisection for AOS/LOS, golden-section for TCA).
- CLI: `leo-pnt tle update`, `leo-pnt passes --site configs/site.yaml [--save NAME]`.

## Acceptance criteria (measured)

All numbers below are from saved runs; label **REAL DATA** (real published TLEs, no RF
received).

| Criterion | Result | Source |
|---|---|---|
| Frames/time unit tests pass | 32 passed, 1 skipped (live-network test, opt-in) | `pytest -q` |
| Propagated positions match Skyfield to < 1 m | max ITRS position difference **0.000218 m**, RMS 0.000073 m; max velocity difference 0.000061 m/s (14 satellites × 1441 epochs, 24 h) | `results/2026-12-16_week01_validation/metrics.json` |
| `leo-pnt passes` prints correct passes | 62 passes vs 62 from Skyfield `find_events`; max AOS/TCA/LOS difference 0.249 / 0.117 / 0.255 s; max-elevation difference ≤ 0.0006° | same |
| Demo | 62 complete Orbcomm passes over the Greenwich test site in 24 h from 2026-12-16 06:00 UTC (10° mask), max elevation up to 88.1°, mean duration 497 s, max geometric Doppler at 137.5 MHz 3089 Hz; TLE ages 0.30–1.22 d at window start | `results/2026-12-16_week01_passes/` |

The 3.09 kHz maximum Doppler agrees with the brief's "~3 kHz at 137 MHz" estimate.

Lint/type checks: `ruff check .` clean, `ruff format --check .` clean, `mypy leo_pnt`
(strict) clean on 17 source files.

Demo excerpt:

```
# orbcomm passes over greenwich-test-site (51.4769, -0.0005, 46 m), mask 10.0 deg
# window 2026-12-16T06:00:00.000Z + 24 h, 14 TLEs, 62 complete passes
satellite         NORAD  AOS (UTC)                TCA (UTC)                LOS (UTC)                dur[s]  maxEl ...
ORBCOMM FM108     41187  2026-12-16T06:18:38.496Z 2026-12-16T06:21:49.729Z 2026-12-16T06:25:00.605Z    382   17.0 ...
ORBCOMM FM116     41189  2026-12-16T06:25:56.738Z 2026-12-16T06:30:06.447Z 2026-12-16T06:34:16.621Z    500   26.8 ...
```

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q && ruff check . && mypy leo_pnt
python scripts/week01_validation.py                       # offline, fixture TLEs
leo-pnt tle update -c orbcomm
leo-pnt passes --site configs/site.yaml --start 2026-12-16T06:00:00Z --hours 24 --save week01_passes
```

(The saved pass demo used TLEs downloaded from CelesTrak at 2026-12-16T04:23:18Z; a later
download gives slightly different TLEs.)

## Brief corrections / notes

- Orbcomm: CelesTrak lists 8 OG2 + 6 OG1 objects, not "~12 OG2"; transmitting status is
  unverified (see `docs/AUDIT.md`).
- Polar motion is neglected in TEME→ITRS (documented, < ~15 m at LEO radius; same convention
  as Skyfield's default ITRS). Revisit when the EKF reaches metre level.
- Passes that are not complete inside the window are not reported (documented in
  `channel/geometry.py`).

## Next (Week 2)

Doppler model, measurement simulator, static batch LS, Monte Carlo, Walker generator,
`ephemeris_io.py`; plus the Sec 16.5 GNSS items (RINEX/UBX readers, broadcast ephemeris).

<!-- figures:begin -->
## Figures

Regenerate with `leo-pnt report --week 1`. Every figure is built from saved runs in `results/` (or recomputed from their configuration); titles carry the SIMULATED / REAL DATA label.

![Sky plot of Orbcomm passes over 6 h (SGP4 from the checked-in TLE fixture).](figures/WEEK_01/w1_skyplot.png)

*Sky plot of Orbcomm passes over 6 h (SGP4 from the checked-in TLE fixture).*

![Elevation and geometric Doppler (137.5 MHz nominal carrier) for each pass.](figures/WEEK_01/w1_elevation_doppler.png)

*Elevation and geometric Doppler (137.5 MHz nominal carrier) for each pass.*

![Sub-satellite ground tracks over 2 h.](figures/WEEK_01/w1_ground_tracks.png)

*Sub-satellite ground tracks over 2 h.*

![Week 1 acceptance check: our SGP4 and pass predictor against Skyfield.](figures/WEEK_01/w1_validation.png)

*Week 1 acceptance check: our SGP4 and pass predictor against Skyfield.*

<!-- figures:end -->
