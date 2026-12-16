# EKF design (v1, Week 5)

Code: `leo_pnt/estimation/ekf.py`. Monte Carlo harness: `leo_pnt/sim/ekf_runner.py`.
Measurement models and Jacobians are shared with the batch solver (`estimation/models.py`,
see `MEASUREMENT_MODELS.md`), so the two estimators always use the same physics.

## State (ECEF, UTC epochs)

| Block | Size | Unit | Model |
|---|---|---|---|
| `pos` | 3 | m | static: random walk with PSD `q_pos_static` (default 1e-10 m²/s); cv: integrated velocity |
| `vel` | 3 | m/s | static: held at 0 (P = 1e-12); cv: white acceleration, PSD `q_acc` per axis |
| `drift:<fe>` | 1 per front end | m/s | `D = c·(ẏ_clock + LO)`, random walk, PSD `c²·2π²·h₋₂` |
| `bias:<fe>:<system>` | 1 per front end and GNSS system (pseudoranges only) | m | `dB/dt = D` + white FM, PSD `c²·h₀/2` |
| `df:<sat>` | 1 per satellite (constellations with unknown transmit offsets) | m/s | random walk, PSD `sat_freq_rw_psd` |

The clock block uses the two-state oscillator model of Brown & Hwang, and the code is the same
as `sim/clocks.py::OscillatorProfile.q_matrix`. A test checks that the filter's Q equals
`c²·q_matrix(dt)`. Each front end has its own oscillator: separate SDRs and GNSS receivers do
not share a clock unless they are wired to one. A shared reference is a Week 7 option (LO states).

Oscillator parameters (`sim/clocks.py`) are literature orders of magnitude, **not measured on
our hardware**:

| Profile | h₀ | h₋₂ | Initial offset σ |
|---|---|---|---|
| TCXO | 2e-19 | 2e-20 | 0.5 ppm |
| OCXO | 8e-20 | 4e-23 | 0.05 ppm |

They are to be replaced by an Allan-deviation measurement of the real RTL-SDR against GNSS time
(PENDING HARDWARE, Week 5 list).

## Update

1. Predict the state and covariance to the epoch: `F`, `Q` from the blocks above.
2. Predict all rows of the epoch: `predict(..., bias_rate=False)`. The filter carries the
   current `B`, not the batch convention `B0 + D·t`.
3. Gate each row by its own NIS, `y²/(HPHᵀ+R) ≤ χ²₁(gate_p)`. The default is `gate_p = 0.999`;
   Monte Carlo consistency runs use 0 (no gate), so NIS is not truncated.
4. Vector update with the accepted rows, Joseph form, then symmetrise.
5. Store the prediction, the update, `F` and the epoch NIS (dof = rows used).

The RTS smoother (`rts_smooth`) runs backwards over the stored history:
`G = P_k Fᵀ P⁻_{k+1}`.

## Consistency tests

With N Monte Carlo runs and the truth drawn from the filter's own prior:

- **NEES**, full state without the velocity block for a static receiver. At each epoch the
  mean over runs must lie in `[χ²_{0.025}(N·n)/N, χ²_{0.975}(N·n)/N]`. We report the fraction
  of epochs inside the band and the time-averaged NEES/n.
- **NIS**, at each epoch: Σ NIS over runs against χ²(Σ dof).

The fraction-in-band figure is **not** a set of independent trials. For static states the
errors at successive epochs are almost the same random variable, so one run of bad luck moves
every epoch together. Three seeds of the same scenario (Week 5 report) gave 50%, 77% and 98% of
epochs in band, with time averages of 0.94 to 1.08. The time average across seeds is the more
useful number.

## Known limits of v1

- No orbit-error or ionosphere states (Week 6). The same orbits are used for truth and the
  filter, so the simulated accuracy is optimistic for real TLE-based use.
- Pseudoranges carry white noise only: no satellite-clock error, multipath, troposphere or
  ionosphere. The cm-level GNSS+LEO numbers in the Week 5 report are a check of the filter,
  not a performance claim.
- Static and constant-velocity motion only. IMU and baro come in Week 10.
