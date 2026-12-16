# LEO-PNT

SDR-based positioning, navigation and timing (PNT) from low-Earth-orbit (LEO) satellites:
signals of opportunity (Orbcomm, Meteor-M, Iridium; optional Globalstar/Starlink), fused with
GNSS, plus simulation of a proposed dedicated LEO-PNT constellation. The full specification is
in [docs/LEO_PNT_BRIEF.md](docs/LEO_PNT_BRIEF.md); progress is in [docs/weekly/](docs/weekly/).

Status: **Week 9**: time/frames, SGP4 and passes; Doppler models and static batch LS;
SDR I/O, synthetic IQ, Orbcomm carrier tracking and EM-simulated antennas; satellite
association, mirror-aware initialisation and a static Doppler fix (`leo-pnt fix`);
EKF v1 + RTS smoother with NEES/NIS-consistent Monte Carlo and tight GNSS+LEO (docs/EKF_DESIGN.md);
EKF v2 with TLE orbit-error (RIC/CW) and ionosphere states; weekly figures (`leo-pnt report --week N`);
Meteor-M LRPT front end and Orbcomm + Meteor fusion; Iridium burst front end (wraps gr-iridium, bits dropped),
three-constellation fusion, innovation FDE and protection levels; constellation trade study
(`leo-pnt trade`, docs/CONSTELLATION_TRADE.md) and an optional Orekit cross-check (`leo-pnt orekit-check`).
All results so far are SIMULATED; the real-data steps are listed as PENDING HARDWARE
in the weekly reports.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
ruff check . && mypy leo_pnt

leo-pnt tle update --constellation orbcomm          # fetch + cache TLEs from CelesTrak
leo-pnt passes --site configs/site.yaml --hours 24  # predict passes for a site
```

`leo-pnt passes --tle-file tests/fixtures/orbcomm_2026-12-16.tle --start 2026-12-16T06:00:00Z`
runs fully offline with the checked-in fixture.

## Layout

```
leo_pnt/core       time scales, frames, typed data model, config models
leo_pnt/orbits     TLE fetch/cache, vectorised SGP4
leo_pnt/channel    geometry and pass prediction
leo_pnt/apps       `leo-pnt` CLI
leo_pnt/association  carrier tracks -> satellites (TLE Doppler fit + Hungarian)
leo_pnt/estimation batch LS, initialisation (TCA mirror pair, grid), static fix
leo_pnt/antennas   NEC2 wire antennas, analytic patch, pattern tables (docs/ANTENNAS.md)
leo_pnt/sensors    (Week 2+) GNSS / IMU / baro readers
configs/           constellation, site, receiver, scenario, filter, antenna YAML
results/           saved runs (config, metrics, git commit), labelled SIMULATED or REAL DATA
data/              git-ignored: TLE cache, IQ recordings (see data/README.md)
```

## Legal and ethical note: receive-only

This project only **receives**. It uses carrier frequency, timing, Doppler and public
ephemeris/telemetry. It never transmits, and it never decodes, stores or publishes the
content of user communications (for example Iridium voice or messages, or Orbcomm subscriber
messages). Front ends that pass through demodulators (e.g. gr-iridium) keep only the
frequency, time and satellite-identification fields needed for navigation. Check your local
radio regulations before receiving or recording any signal.

## Conventions

SI units internally (m, s, Hz, rad). Every position/velocity carries its frame (TEME, GCRS,
ITRS, ENU, RIC) and every epoch its time scale (UTC, TAI, GPS, TT). Every number in the docs
comes from a saved run under `results/`.
