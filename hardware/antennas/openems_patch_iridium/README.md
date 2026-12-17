# openems_patch_iridium: build package (SIMULATED design, not yet built or measured)

Source design: `configs/antennas/openems_patch_iridium.yaml`, simulated in `results/2026-12-17_week09_patch_iridium_nominal_400k` (openEMS FDTD).
Every number below is from that simulation or from the config. Nothing here is measured.

## Stack-up
- Substrate: Rogers RO4003C, thickness 1.524 mm, εr 3.38 (assumed in the simulation),
  tan δ 0.0027. Copper 35 µm both sides.
- Top: patch copper only. Bottom: full ground plane (70.0 × 70.0 mm), with a
  4.2 mm clearance around the probe.
- Feed: 4-hole flange SMA on the ground side. Its centre pin goes through the
  1.3 mm hole and is soldered to the patch at x = -12.10 mm, y = 0
  (12.00 mm from the patch edge, on the centre line). Check the pin, insulator and
  flange sizes against your connector's datasheet; the drill file assumes typical values.
- Polarization: RHCP. The corner cut on the anti diagonal sets the sense; cutting the other
  diagonal gives the opposite sense.

## Files
- `gerber/top_copper.gtl`, `gerber/bottom_copper.gbl`, `gerber/board_outline.gko`,
  `gerber/drill.drl` (RS-274X / Excellon, mm, origin = patch centre).
- `dxf/patch.dxf` (mm, layers PATCH, BOARD, FEED, GND_CLEAR, MOUNT), for a CNC mill.
- `drawing.svg`, `drawing.pdf`: dimensioned drawing.

## Simulated performance at zenith
| Frequency | Axial ratio | RHCP gain |
|---|---|---|
| 1616.00MHz | 3.54 dB | 5.31 dBi |
| 1621.25MHz | 1.74 dB | 5.44 dBi |
| 1626.50MHz | 3.90 dB | 5.26 dBi |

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
- A single-feed corner-cut patch shows a broad dip, often with two shallow minima
  (its two orthogonal modes). The design centre is 1621.25 MHz.
- **Size**: the resonance moves about -33.6 MHz per +1 mm of patch side. Trimming copper
  from all four edges evenly raises the frequency. Copper tape on the edges lowers it.
- **Corner cuts** set the mode split, and with it the axial ratio. Change them only in
  0.1 mm steps, and only on both cut corners equally.
- A NanoVNA cannot measure axial ratio. Check it by receiving a known carrier with a linear
  test antenna rotated in 45° steps (the level should vary by less than 3 dB), or compare
  the RHCP and LHCP signal strengths from real satellite signals.
- Save every sweep as a Touchstone `.s1p` in `data/antenna_measurements/` and log it as REAL DATA.

## Tolerance warning
See `docs/ANTENNAS.md`. Single-feed CP patches are narrowband in axial ratio: ±0.1 mm on the
side or ±0.05 on εr can push the in-band axial ratio over 3 dB.
