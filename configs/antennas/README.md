# configs/antennas

One YAML per antenna (brief Section 15). Run `leo-pnt antenna sim configs/antennas/<file>.yaml --save <name>`.

| File | Antenna | Model |
|---|---|---|
| `vdipole_137.yaml` | 120° V-dipole, 137.5 MHz | NEC2 (PyNEC) |
| `qfh_137.yaml` | Quadrifilar helix, RHCP, 137.5 MHz | NEC2 (PyNEC) |
| `turnstile_137.yaml` | Crossed drooping dipoles in quadrature | NEC2 (PyNEC) |
| `patch_iridium_fr4.yaml` | Corner-truncated RHCP patch, 1621.25 MHz, FR-4 | analytic cavity model |
| `patch_iridium_ro4003c.yaml` | same on RO4003C | analytic cavity model |

`design: auto` means the dimensions are chosen by the optimiser in `leo_pnt/antennas/wire.py`
(match and circularity at the design frequency); the chosen values are written to the
results directory. Ground: the antenna is on a building roof, modelled as a lossy half-space
with concrete-like constants (assumed, listed under `unverified`).
