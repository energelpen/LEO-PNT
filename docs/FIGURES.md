# Figure gallery

The key figures of each week on one page. Every figure is built by `leo-pnt report --week N`
from saved runs in `results/` and carries its label in the title. **Everything here is
SIMULATED**: no hardware has been built or measured yet. The full set, with the numbers behind
each figure, is in `docs/weekly/WEEK_XX.md`.

## Week 1: orbits and pass prediction

![Orbcomm sky plot](weekly/figures/WEEK_01/w1_skyplot.png)

*Orbcomm passes over 6 h, propagated with SGP4 from the checked-in TLEs.*

![Elevation and Doppler](weekly/figures/WEEK_01/w1_elevation_doppler.png)

*Elevation and geometric Doppler at 137.5 MHz for each pass.*

## Week 2: Doppler positioning and the Cramér-Rao bound

![Orbcomm-only errors](weekly/figures/WEEK_02/w2_sop_errors.png)

*Orbcomm-only static batch least squares: Monte Carlo errors inside the CRLB ellipse.*

![RMS vs CRLB](weekly/figures/WEEK_02/w2_rms_vs_crlb.png)

*Monte Carlo RMS error against the Cramér-Rao bound, per axis.*

## Week 3: VHF antennas and carrier tracking

![VHF antennas](weekly/figures/WEEK_03/w3_elevation_cuts.png)

*RHCP gain vs elevation of the V-dipole, QFH and turnstile (NEC2).*

![QFH](weekly/figures/WEEK_03/w3_antenna_qfh_137.png)

*QFH: S11, pattern cuts and axial ratio.*

![Tracking](weekly/figures/WEEK_03/w3_tracking.png)

*Carrier tracking on synthetic IQ: tracked vs true Doppler.*

## Week 4: from tracks to a position

![Grid cost](weekly/figures/WEEK_04/w4_grid_cost_all.png)

*Grid-search cost around the prior, five satellites.*

![Mirror solution](weekly/figures/WEEK_04/w4_mirror.png)

*Every batch solution and its error: the mirror solution is rejected by the χ² test.*

## Week 5: extended Kalman filter

![EKF error vs sigma](weekly/figures/WEEK_05/w5_error_sigma_orbcomm_tcxo.png)

*Orbcomm static EKF: Monte Carlo RMS error against the filter's 1σ.*

![EKF comparison](weekly/figures/WEEK_05/w5_compare.png)

*EKF, RTS smoother and batch LS: accuracy and consistency per scenario.*

## Week 6: orbit-error and ionosphere states

![Ablation](weekly/figures/WEEK_06/w6_ablation.png)

*What modelling orbit error and the ionosphere buys: accuracy and covariance honesty.*

![TLE age](weekly/figures/WEEK_06/w6_tle_age.png)

*Static Orbcomm accuracy as the TLE ages.*

## Week 7: adding Meteor-M

![Fusion](weekly/figures/WEEK_07/w7_fusion.png)

*Orbcomm only vs Orbcomm + Meteor (one SDR or two).*

![Visibility](weekly/figures/WEEK_07/w7_visibility.png)

*VHF satellites in view: Meteor fills some Orbcomm gaps.*

## Week 8: Iridium and integrity

![Three constellations](weekly/figures/WEEK_08/w8_three_const.png)

*Adding Iridium to Orbcomm + Meteor.*

![Integrity](weekly/figures/WEEK_08/w8_integrity.png)

*Fault detection and exclusion, and protection levels.*

## Week 9: constellation trade study

![SoP](weekly/figures/WEEK_09/w9_sop.png)

*Signals of opportunity: satellites in view and availability, GPS for reference.*

![Designs](weekly/figures/WEEK_09/w9_designs.png)

*Dedicated LEO-PNT designs: availability and PDOP against satellite count.*

![Orekit](weekly/figures/WEEK_09/w9_orekit.png)

*Walker propagation checked against Orekit over 7 days.*

## Week 10: GNSS + LEO fusion (runs still being added)

![Modes](weekly/figures/WEEK_10/w10_modes.png)

*GNSS only, LEO only and tight GNSS+LEO: horizontal error per case. "n/a" marks runs not finished yet.*

![Jamming and spoofing](weekly/figures/WEEK_10/w10_jam_spoof.png)

*GNSS jamming holdover and spoofing.*

![Urban](weekly/figures/WEEK_10/w10_urban.png)

*Urban canyon: error over time per mode.*

## Constellation search (pymoo NSGA-II)

![NSGA-II](weekly/figures/WEEK_10/w10_nsga2.png)

*Left: 158 designs searched, Pareto front outlined. Right: the winners re-checked on a 4° grid
over 3 days. The 208-satellite design beats the 216-satellite Week 9 baseline.*

## Antennas (openEMS)

![Dual-feed Iridium](weekly/figures/WEEK_10/w10_patch_iridium_dual.png)

*Dual-feed Iridium patch with a 90° hybrid, the design to build: match, RHCP gain and axial
ratio, compared with the single-feed patch (dotted).*

![Single-feed Iridium](weekly/figures/WEEK_10/w10_patch_iridium.png)

*Single-feed corner-cut Iridium patch.*

![Tolerance](weekly/figures/WEEK_10/w10_patch_tolerance.png)

*Single-feed patch: axial ratio when side, εr or corner cut is slightly off.*

![GNSS L1](weekly/figures/WEEK_10/w10_patch_gnss_l1.png)

*GNSS L1 RHCP patch.*

Build files for every antenna: `hardware/antennas/<name>/` (Gerber, DXF, drawing, BOM, README).
