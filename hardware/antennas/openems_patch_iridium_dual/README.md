# openems_patch_iridium_dual: build package (SIMULATED design, not yet built or measured)

Source design: `configs/antennas/openems_patch_iridium_dual.yaml`, simulated in `results/2026-12-17_week10_patch_iridium_dual_nominal` (openEMS FDTD).
Every number below is from that simulation or from the config. Nothing here is measured.

## Stack-up
- Substrate: Rogers RO4003C, thickness 1.524 mm, εr 3.38 (assumed in the simulation),
  tan δ 0.0027. Copper 35 µm both sides.
- Top: patch copper only. Bottom: full ground plane (70.0 × 70.0 mm), with a
  4.2 mm clearance around the probe.
- Feeds: two 4-hole flange SMAs on the ground side.
  Feed A at x = -8.50 mm, y = 0; feed B at x = 0, y = -8.50 mm
  (both 16.00 mm from their edge, on the centre
  lines). Connect them to the two outputs of a 90° hybrid coupler for this band: feed A to the
  0° output, feed B to the −90° output gives RHCP (as simulated); swapping them gives the opposite
  sense. Terminate the hybrid's isolated port in 50 Ω: reflections from the patch end up there.
  Use equal-length cables from the hybrid to the two feeds (a length error is a phase error).
- Polarization: RHCP, set by the hybrid phasing. The patch is square with no corner cuts.

## Files
- `gerber/top_copper.gtl`, `gerber/bottom_copper.gbl`, `gerber/board_outline.gko`,
  `gerber/drill.drl` (RS-274X / Excellon, mm, origin = patch centre).
- `dxf/patch.dxf` (mm, layers PATCH, BOARD, FEED, GND_CLEAR, MOUNT), for a CNC mill.
- `drawing.svg`, `drawing.pdf`: dimensioned drawing.

## Simulated performance at zenith
| Frequency | Axial ratio | RHCP gain |
|---|---|---|
| 1616.00MHz | 0.14 dB | 5.31 dBi |
| 1621.25MHz | 0.14 dB | 5.48 dBi |
| 1626.50MHz | 0.16 dB | 5.40 dBi |

## Milling and assembly
1. Measure the board thickness with calipers. If it differs from 1.524 mm, stop: the
   design must be re-simulated for the real thickness.
2. Mill the top copper with an isolation path around the patch and remove the copper outside
   it. Do not mill the ground side except the 4.2 mm probe clearance.
3. Measure the milled patch side and corner cuts with calipers (to 0.05 mm) and write them down.
4. Drill the probe and flange holes. Fit the SMA from the ground side, solder the flange to the
   ground and the pin to the patch with a small, flat joint.

## NanoVNA tuning
- Calibrate SOL at the end of the cable you will use. Measure S11 from 1.50 to 1.75 GHz.
- Measure each feed on its own, with the other feed terminated in 50 Ω (not through the
  hybrid): each should show one dip near the design centre, and the two dips should match.
  Then measure the hybrid input with both feeds connected: it looks well matched even when the
  feeds are not, because reflections go to the isolated port, so judge the match per feed. The design centre is 1621.25 MHz.
- **Size**: the resonance moves about -33.1 MHz per +1 mm of patch side. Trimming copper
  from all four edges evenly raises the frequency. Copper tape on the edges lowers it.
- **Feed position** sets the match depth: moving a probe 1 mm toward the patch centre
  lowers its input resistance. The simulated design value is 16.0 mm from the edge.
- A NanoVNA cannot measure axial ratio. Check it by receiving a known carrier with a linear
  test antenna rotated in 45° steps (the level should vary by less than 3 dB), or compare
  the RHCP and LHCP signal strengths from real satellite signals.
- Save every sweep as a Touchstone `.s1p` in `data/antenna_measurements/` and log it as REAL DATA.

## Tolerance warning
See `docs/ANTENNAS.md`. With a dual feed the axial ratio comes from the hybrid's phase and
amplitude balance, not from the patch dimensions, so build errors mainly shift the match.
A 1 dB amplitude imbalance alone gives about 1 dB axial ratio; a 10° phase error alone about 1.5 dB.
