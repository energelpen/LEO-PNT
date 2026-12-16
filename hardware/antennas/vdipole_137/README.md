# vdipole_137: build package (SIMULATED design, NEC2; not yet built or measured)

Source design: `results/2026-12-16_week03_antenna_vdipole_137`. Measure lengths along the conductor centre line; add 2 × the bend allowance of your tube.

## Cut list
- Two arms of **504 mm**, each measured from the feed gap: 3 mm aluminium rod or tube.
- Angle between the arms: **120°**, horizontal, with a 40 mm feed gap.
- Orientation: point the opening of the V north or south, so the null of the pattern falls
  east-west, where the near-polar orbits are least often seen.

## Feed
- Shield to one arm and centre to the other. Put a 1:1 current balun, or 4–6 clamp-on
  ferrites, at the feed point.
- Simulated Z_in is near 50 Ω, so no matching network is needed.

## NanoVNA tuning
- Sweep 124–151 MHz. The resonance moves about -0.14 MHz per +1 mm of total arm length
  (both arms). Trim both arms equally: 1 mm off each arm raises the frequency by about
  0.27 MHz.
- The commonly quoted 53 cm arms resonate near 131 MHz in this model, because rod diameter
  and gap matter. Start long and trim.
