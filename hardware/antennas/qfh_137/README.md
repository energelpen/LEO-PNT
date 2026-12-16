# qfh_137: build package (SIMULATED design, NEC2; not yet built or measured)

Source design: `results/2026-12-16_week03_antenna_qfh_137` (loop lengths tuned in NEC2 for match and zenith
circularity at 137.50 MHz, RHCP). Measure lengths along the conductor centre line; add 2 × the bend allowance of your tube.

## Cut list (mm)
Each loop: two horizontal radials across the mast (top and bottom), and two helical legs
that each make a half turn.

| Loop | Total length | Diameter D | Height H | Horizontals | Helical legs |
|---|---|---|---|---|---|
| large | 2366 | 314 | 714 | 2 × 314 | 2 × 869 |
| small | 2210 | 294 | 667 | 2 × 294 | 2 × 811 |

Conductor: 6 mm copper or aluminium tube (as simulated). Thinner wire changes the
resonance: re-run `leo-pnt antenna sim` with the real radius before cutting.

## Former / jig
- Mast: 32 mm PVC pipe (ASSUMPTION; any non-metallic mast works).
- Spreaders: print `stl/spreader_large.stl` ×5 and `stl/spreader_small.stl` ×5 (PETG or ASA
  for UV), or cut them from the DXF. Holes are 6.4 mm for the tube and
  32.4 mm for the mast.
- The spreaders are longer than most printer beds (about 332 mm). Print
  each one in two halves joined at the mast, or cut them from 6 mm plywood or acrylic using the
  DXF.
- The small loop's top radial sits 15 mm below the large loop's, as simulated, so the two
  feed points do not touch.
- Spreader positions, measured down from each loop's own top radial:

| Step | Large loop z [mm] | Small loop z [mm] | Rotation [deg] |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 179 | 167 | 45 |
| 2 | 357 | 334 | 90 |
| 3 | 536 | 501 | 135 |
| 4 | 714 | 667 | 180 |

  For RHCP the helix turns counter-clockwise going down, seen from above, and the
  small loop sits 90° clockwise from the large one. This mirrors the NEC2 base geometry, so
  check the sense against `leo_pnt/antennas/wire.py::qfh` before you start.

## Feed and balun
- Both loops are fed in parallel at the top: the coax shield goes to one side of both top
  radials, and the centre to the other side.
- Run the coax down inside the mast, or taped along one leg of the large loop ("infinite
  balun"), so no common-mode current flows on the outside of the shield.
- Simulated Z_in at the design frequency is close to 50 Ω (see `docs/ANTENNAS.md`), so no
  matching network is planned. Add 3–4 ferrite clamp-on beads on the coax below the antenna.

## Assembly
1. Cut and bend the tubes. Keep the bend radius small and the same for every bend.
2. Slide the spreaders onto the mast at the heights above, and rotate each one 45° from the
   one above.
3. Thread the helical legs through the spreader holes. Close each loop at the bottom radial
   (solder or crimp).
4. Make the top feed connections, weatherproof them, and fit the ferrite beads.

## NanoVNA tuning
- Sweep 124–151 MHz. The design dip is at 137.50 MHz.
- The resonance moves about -0.06 MHz per +1 mm of loop length. Lengthening a loop
  lowers the frequency; shortening raises it.
- Change both loops by the same percentage, because their ratio sets the circularity.
- Measure on the roof at the final height, since nearby metal and the roof move the dip.
  Save the `.s1p` as REAL DATA.
