# turnstile_137: build package (SIMULATED design, NEC2; not yet built or measured)

Source design: `results/2026-12-16_week03_antenna_turnstile_137`. Measure lengths along the conductor centre line; add 2 × the bend allowance of your tube.

## Cut list
- Four arms of **520 mm**, drooping 30° below horizontal, crossed at 90°.
- Phasing: a 90° delay line is a quarter wave of coax, **360 mm** for velocity factor
  0.66 (solid-PE RG-58/RG-59; check your cable's velocity factor). This replaces the ideal hybrid
  in the simulation.
- The simulated per-port impedance (about 60 + j32 Ω) is not 50 Ω, and the match is
  marginal (−10.7 dB). A 75 Ω quarter-wave phasing line is the classic fix. Simulate the
  real feed network before building; until then the QFH is the recommended VHF antenna.

## NanoVNA tuning
- Resonance moves about -0.13 MHz per +1 mm of total dipole length.
