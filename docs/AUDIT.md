# Repository audit (Week 1)

Date: 2026-12-16. Audited: `https://github.com/energelpen/LEO-PNT` (cloned to
`Documents/Personal Projects/LEO-PNT`).

## What existed

**Nothing.** The GitHub repository was empty: `git clone` reported "You appear to have cloned
an empty repository", with no commits, no branches and no files. There was therefore no
existing code to integrate with, reuse, delete or rewrite, and no conflicts with the brief.

## What was added before Week 1 code

| Commit | Content |
|---|---|
| `docs: add project spec ...` (on `main`) | `CLAUDE.md`, `docs/LEO_PNT_BRIEF.md` exactly as supplied by the user, plus `.gitignore` |
| `docs: add antenna EM design (Sec 15) and GNSS+LEO fusion (Sec 16) to brief` (on `week-01`) | User-requested extension: antenna EM design/simulation (NEC2, openEMS) and loose/tight GNSS+LEO fusion with spoofing checks; new `antennas/` and `sensors/` packages in the architecture |

The repo copies are identical to the copies in `Personal Projects/_leo-pnt-inputs/`
(the originals, before the Sec 15/16 edit, are kept in `_leo-pnt-inputs/original_2026-12-16/`).

## Architecture decisions taken (Week 1)

- Package `leo_pnt` laid out as in brief Section 3. Week 1 implements `core/`, `orbits/tle.py`,
  `orbits/sgp4_prop.py`, `channel/geometry.py`, `apps/cli.py`; `antennas/` and `sensors/`
  exist as documented placeholders; `configs/antennas/`, `receivers/`, `scenarios/`,
  `filters/` exist with READMEs.
- Pass prediction lives in `channel/geometry.py` (with look angles and range rate), as the
  brief's tree places "pass prediction" there.
- Time tags: integer MJD + seconds-of-day in an explicit scale (UTC/TAI/GPS/TT), converted with
  Skyfield's built-in (offline) leap-second table. Astropy is a dev-only cross-check.
- TEME -> ITRS uses GMST-82 (the SGP4 convention), polar motion neglected; this matches
  Skyfield's default ITRS to 0.22 mm (saved run `results/2026-12-16_week01_validation/`).
- Packaging with `pip install -e .[dev]` (hatchling). `uv` is not installed on this machine;
  the project also works with `uv sync` since it is a standard `pyproject.toml`.

## Brief items found out of date or unverified

| Item | Brief says | Found | Action |
|---|---|---|---|
| Orbcomm OG2 count | "~12 OG2 operational (verify)" | CelesTrak `GROUP=orbcomm` on 2026-12-16 lists 14 objects: 6 OG1 (FM04, FM06, FM19, FM20, FM27, FM32) and 8 OG2 (FM108, 109, 110, 112, 113, 116, 117, 118). Being listed does not prove transmission. | Stored in `configs/constellations/orbcomm.yaml` with source and `verified_on`; transmitting status listed under `unverified` |
| Orbcomm per-channel frequencies | not given | Not verified (only the 137–138 MHz band, SDPSK 4800 bit/s and 12+1 channel plan were confirmed) | Left out of config; listed under `unverified` |

## Open questions for the user

1. The repo was empty, so I created `main` with only the original spec files and opened the
   Week 1 work as a PR from `week-01`. Is `main` as the default branch fine?
2. Licence: `pyproject.toml` says "Proprietary (not yet chosen)". Which licence do you want
   (MIT/BSD-3/Apache-2.0/GPL-3.0)? GPL tools (gr-iridium, openEMS) are only wrapped as
   external processes, so any licence works.
3. Test site: demos use a public site (Royal Observatory Greenwich). For real passes, give me
   your antenna location (or put it in a local, git-ignored `configs/site.local.yaml`).
