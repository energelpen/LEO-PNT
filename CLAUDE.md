# CLAUDE.md — LEO-PNT

The full specification is in `docs/LEO_PNT_BRIEF.md`. Read it before starting any milestone.

## Project in one line
SDR-based LEO positioning receiver using signals of opportunity (Orbcomm, Meteor-M, Iridium, optional Globalstar/Starlink) plus simulation of a proposed dedicated LEO-PNT constellation, with a multimodal error-state EKF that estimates orbit and clock errors, tightly fused with existing GNSS, and EM-simulated designs of every antenna used.

## Working rules
- Work one milestone (week) at a time from Section 12 of the brief. At the end of each: tests green, demo command runs, `docs/weekly/WEEK_XX.md` written, then stop and summarize.
- Never invent results. Every number in docs comes from saved runs in `results/`, labelled SIMULATED or REAL DATA.
- Integrate with existing code; ask before deleting or rewriting anything that already exists.
- Open-source only (no MATLAB). Prefer existing libraries listed in Section 4 of the brief.
- SI units internally; every state carries its frame and time scale.
- Every antenna we use is designed and EM-simulated with open-source tools (NEC2 for wire antennas, openEMS for patches); simulated patterns feed the link budget (brief Section 15).
- GNSS is a measurement source, not only ground truth: support loose and tight GNSS+LEO fusion and GNSS/LEO consistency checks for spoofing (brief Section 16).
- Receive-only. Never decode or store the content of user communications.
- Small commits with clear messages. Never commit IQ recordings or large data.

## Commands
- `uv sync` / `pip install -e .[dev]`
- `pytest -q`
- `ruff check . && mypy leo_pnt`
- `leo-pnt --help`
