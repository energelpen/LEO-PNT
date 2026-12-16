# Antennas: design and EM simulation (brief Section 15)

Every number in this file comes from a saved run under `results/`. All of them are
**SIMULATED**. Nothing has been built or measured yet (see "Pending hardware" at the end).

Reproduce any antenna with:

```
leo-pnt antenna sim configs/antennas/<name>.yaml --save week03_antenna_<name>
leo-pnt antenna compare --tle-file tests/fixtures/orbcomm_2026-12-16.tle --start 2026-12-16T06:00:00Z --hours 24 [--min-el 10]
```

Each run directory holds `pattern.npz/.json` (the table the link budget loads), `pattern.csv`
(el, az, RHCP, LHCP, axial ratio), `s11.csv`, `summary.png`, `config.yaml` and `metrics.json`.

## Conventions

- Elevation above the local horizon, azimuth clockwise from north. Antenna x = east, y = north.
- Gains are **realised** gains in dBi, so the 50 Ω mismatch at the design frequency is already
  subtracted.
- RHCP and LHCP follow the IEEE convention. A test checks the sign of the code against an
  axial-mode right-handed helix, which must radiate RHCP along its axis
  (`tests/test_week3_antennas.py::test_cp_convention_axial_mode_helix_is_rhcp`).
- "Gain for an RHCP transmitter" means the RHCP component. A linearly polarised antenna therefore
  loses about 3 dB against a CP satellite. Orbcomm's polarization is listed as unverified in
  `configs/constellations/orbcomm.yaml`.
- Rooftop ground: the antenna base is 1.5 m above a lossy half-space with ε_r = 5 and
  σ = 0.01 S/m (NEC2 Sommerfeld ground). These concrete-like constants are **assumed**.
- Tools: NEC2 method of moments through PyNEC 2.4.1 (GPL-3), imported as a library and not
  vendored. The patches use an analytic cavity model. An openEMS FDTD check is pending your
  approval to install openEMS.

## VHF 137.5 MHz (Orbcomm, Meteor-M)

Designs come from `leo_pnt/antennas/wire.py`:

- **V-dipole:** the arm length is tuned for minimum |S11| in free space.
- **QFH:** the two loop lengths are tuned together for match and zenith circularity.
- **Turnstile:** fixed arms of 0.52 m, 30° droop, fed by an ideal 90° hybrid.

| | V-dipole 120° | QFH (RHCP) | Turnstile (RHCP) |
|---|---|---|---|
| Dimensions | arms **0.504 m**, 3 mm rod, 4 cm gap | loops **2.366 m / 2.210 m**; D × H = 0.314 × 0.714 m and 0.294 × 0.667 m; 6 mm tube | arms 0.52 m, 30° droop |
| Z_in at 137.5 MHz (roof) | 56.9 + j2.5 Ω | 50.2 − j2.6 Ω | 60.4 + j31.9 Ω (per port) |
| S11 at 137.5 MHz | −23.3 dB | −31.6 dB | −10.7 dB |
| S11 < −10 dB bandwidth | 9.0 MHz | 9.5 MHz | 8.5 MHz |
| Radiation efficiency (free space, Al) | 1.00 | 1.01 | 1.00 |
| Axial ratio at zenith | 14.3 dB (linear) | 2.5 dB | 0.5 dB |
| RHCP gain at 10° el (az mean) | −2.7 dBi | **+1.7 dBi** | −0.5 dBi |
| RHCP gain at 30° el | −0.7 dBi | +1.6 dBi | +1.2 dBi |
| RHCP gain at zenith | −0.3 dBi | +4.4 dBi | +3.0 dBi |

Notes:

- Efficiency is integrated on a 5° grid, so values about 1% above 1.0 are numerical error.
  Only conductor loss is modelled.
- The commonly built V-dipole uses arms of about 53 cm. In this NEC2 model (3 mm rod, 4 cm
  feed gap) that length resonates near 131 MHz, and **0.504 m** is matched at 137.5 MHz. Check
  this with a NanoVNA after building; the real feed and rod diameter move it.
- The QFH loop lengths differ by 7%. The model does not include bend radius, feed or balun, and
  each of these shifts resonance.
- Sources: `results/2026-12-16_week03_antenna_{vdipole,qfh,turnstile}_137/metrics.json`.

### Sensitivity (same runs, `metrics.json` → `sensitivity`)

| | −1 cm on resonant lengths | +1 cm | Mast 0.5 m above roof | Mast 3 m |
|---|---|---|---|---|
| V-dipole | S11 −16.1 dB, best at 139.5 MHz | −13.6 dB, best at 134.5 MHz | RHCP at 10° el: −13.2 dBi | 10° el: +0.1 dBi, but −10.4 dBi at 20° (ground lobing) |
| QFH | S11 −26.4 dB, AR 2.7 dB | S11 −23.7 dB, AR 2.4 dB | 10° el: −2.0 dBi | 10° el: +3.1 dBi, 20° el: −0.7 dBi |
| Turnstile | S11 −17.1 dB | S11 −7.5 dB | 10° el: −8.6 dBi | — (see metrics) |

What this means:

- The QFH tolerates ±1 cm build errors.
- Mast height matters for every antenna. Low on the roof costs 4–10 dB at 10° elevation.
  Higher masts add ground-reflection lobes and nulls.
- 1.5 m is the configured default.

### Pass-integrated comparison (real TLE geometry, simulated patterns)

Setup:

- Greenwich test site, 24 h from 2026-12-16T06:00Z, 14 Orbcomm TLEs from the fixture, 10 s step.
- Link: `configs/link/orbcomm.yaml`. **The 12 dBW EIRP is an assumption**: no published satellite
  EIRP was found, and the source says only "transmitter up to about 40 W".
- T_sys = 440 K galactic + 2 dB NF.
- Absolute C/N0 is therefore only indicative. The **differences between antennas** do not depend
  on the EIRP.

| Antenna | Mean C/N0, el > 10° | vs isotropic RHCP 0 dBi | Mean C/N0, all el > 0° | 10th percentile, el > 0° |
|---|---|---|---|---|
| QFH | 75.0 dB-Hz | **+2.4 dB** | 67.1 | 49.6 |
| Turnstile | 73.6 | +0.9 | 65.1 | 47.0 |
| V-dipole | 70.4 | −2.2 | 60.9 | 41.4 |
| Isotropic RHCP | 72.6 | 0 | 70.2 | 67.1 |

Sources: `results/2026-12-16_week03_antenna_compare_orbcomm_el10/` and `..._compare_orbcomm/`.

- The QFH is 4.5 dB better than the V-dipole on average above 10°. Near the horizon (all
  el > 0°) it is 6.1 dB better on the mean and 8.2 dB better on the 10th percentile.
- Over all elevations, an isotropic assumption overestimates the mean C/N0 by 3.1 dB (QFH),
  5.1 dB (turnstile) and 9.3 dB (V-dipole). Most of the gap comes from samples within a few
  degrees of the horizon.
- **Recommendation:** build the QFH as the main VHF antenna and the V-dipole as the cheap
  baseline.

## L-band 1621.25 MHz (Iridium): corner-truncated RHCP patch

The model is analytic: transmission-line sizing, cavity Q factors, CP from mode splitting
(ΔS/S = 1/(2Q)), two-mode input impedance and two-slot far fields over an **infinite** ground
plane (`leo_pnt/antennas/patch.py`).

| | FR-4 (ε_r 4.4, tanδ 0.02, 1.6 mm) | RO4003C (ε_r 3.38, tanδ 0.0027, 1.524 mm) |
|---|---|---|
| Square side | 44.08 mm | 50.15 mm |
| Corner truncation (leg of each triangle) | 6.08 mm | 5.28 mm |
| Probe from edge, on the mode axis (initial value) | 15.6 mm | 17.2 mm |
| Q (total) / radiation efficiency | 26.3 / **0.45** | 45.1 / **0.83** |
| Zenith RHCP realised gain | 2.4 dBi | 5.4 dBi |
| RHCP at 10° el | −4.2 dBi | −1.8 dBi |
| Axial-ratio < 3 dB bandwidth | 21.3 MHz | 12.4 MHz |
| S11 < −10 dB bandwidth (model) | 83.9 MHz | 48.8 MHz |
| Centre shift per +1 mm side | −35.8 MHz | −31.5 MHz |
| Centre shift per +0.2 ε_r | −34.6 MHz | −44.5 MHz |

Sources: `results/2026-12-16_week03_antenna_patch_iridium_{fr4,ro4003c}/metrics.json`.

What this means:

- The Iridium band is only 10.5 MHz wide.
- A 1 mm cutting error, or normal FR-4 ε_r spread, moves the patch by about 3× the band.
- Either material needs openEMS validation, then measurement and trimming.
- RO4003C almost doubles the efficiency (+3 dB gain).
- The model's S11 bandwidth is optimistic: it ignores probe inductance.

Limits that openEMS must check: finite ground plane (back lobe, low-elevation roll-off), surface
waves, probe reactance, and which truncated diagonal gives RHCP for a chosen feed side. The phase
centre and its variation (ANTEX-like table) also come from openEMS. The analytic model has no
phase-centre information.

## Pending hardware / approvals

See `docs/weekly/WEEK_03.md` for the ordered steps.

1. Your approval to install openEMS (FDTD, GPL) for the patch check.
2. Build the QFH and the V-dipole, then measure S11 with a NanoVNA. Save the Touchstone files
   in `data/antennas/` and compare against `s11.csv`.
3. Mill the patch after the openEMS check.
