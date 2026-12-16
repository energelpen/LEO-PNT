# ku_lnb_dish: Ku-band receive options (MODEL ONLY, no custom build)

Brief Section 15: Starlink/OneWeb are a stretch goal. Ku-band antennas are bought, not built.
The numbers below are a simple reflector model (gain = η(πD/λ)², beamwidth ≈ 70λ/D). Parameters
come from `configs/antennas/ku_lnb_dish.yaml` and are ASSUMPTIONS, not measurements.

## Dish options at 11.70 GHz (aperture efficiency 0.6)
| Dish | Gain | Half-power beamwidth | Time a satellite stays in the beam |
|---|---|---|---|
| 0.45 m | 32.6 dBi | 3.99° | 5.0 s |
| 0.60 m | 35.1 dBi | 2.99° | 3.8 s |
| 0.80 m | 37.6 dBi | 2.24° | 2.8 s |

The dwell time is for a satellite at 550 km passing overhead
at 7.6 km/s, as seen by a fixed dish pointed at zenith (worst case).

## What this means
- A fixed dish sees each LEO satellite for only seconds. Useful Doppler tracking needs either
  an az/el rotator driven from the TLE (as for the VHF/L-band passes), or the **bare LNB feed
  horn** pointed at zenith. A typical horn has about 10 dBi (ASSUMPTION) and a
  much wider beam, so you trade gain for visibility time.
- The LNB: a "universal" Ku LNB (9.75/10.6 GHz LO) converts 10.7–12.75 GHz down to
  950–2150 MHz, which an RTL-SDR (up to about 1.7 GHz) or a wider SDR can receive.
  - LNB LO drift is tens of kHz to MHz. Use a **PLL LNB with an external 25/27 MHz reference**
    if you want usable Doppler, otherwise the LO error swamps the satellite Doppler.
  - Power it through a bias-tee (13/18 V selects polarization, the 22 kHz tone selects the band).
- Starlink downlink signal structure and polarization: see brief Section 2 and the published
  research. **Verify before buying**; nothing here is measured.

## NanoVNA
Not applicable at Ku-band with a NanoVNA V1/H (up to 1.5–3 GHz). Check the LNB output with the SDR
instead (noise floor rises when the LNB is powered).
