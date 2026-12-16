"""Meteor-M LRPT front end (brief Sections 2 and 8.4): Doppler from the QPSK carrier.

LRPT is QPSK at about 72 ksym/s (unverified, see ``configs/constellations/meteor.yaml``). The
4th power removes the QPSK modulation, leaving a tone at ``4 f``; the same channelise /
acquire / Kalman-track pipeline as the Orbcomm front end is used with a wider channel and a
higher decimated rate. Receive-only: only the carrier is measured, no image data are decoded.

Because the channel is ~115 kHz wide, the 4th power works only at a healthy in-band SNR: the
squaring loss grows quickly below ~5 dB in-band SNR (see
:func:`~leo_pnt.dsp.tracking.squaring_loss_cn0`), which sets the usable elevation range.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from leo_pnt.dsp.frontends.orbcomm import ChannelResult, OrbcommFrontendConfig, Predictor, process_source
from leo_pnt.sdr.capture import Source

SYMBOL_RATE = 72.0e3


def meteor_config(symbol_rate: float = SYMBOL_RATE, rolloff: float = 0.6, **kw: Any) -> OrbcommFrontendConfig:
    """Front-end configuration for a QPSK LRPT carrier.

    The decimated rate is two samples per symbol; the 4th-power tone of a carrier within
    ``acq_window_hz`` of the predicted Doppler stays well inside that band."""
    cfg = OrbcommFrontendConfig(
        fs_out_hz=2 * symbol_rate,
        detect_threshold_db=6.0,
        min_separation_hz=200e3,
        channel_bw_hz=0.5 * symbol_rate * (1 + rolloff),
        acq_block_s=0.2,
        acq_window_hz=2000.0,
        fdot_search_hz_s=(-60.0, 60.0, 25),
        obs_rate_hz=1.0,
        ref_grid_hz=1e3,
        frontend_id="vhf-sdr",
        tracker={"t_int_s": 0.01, "jerk_psd": 200.0},
    )
    return replace(cfg, **kw)


def process_meteor(
    src: Source,
    duration_s: float,
    channels_hz: list[float],
    predict: dict[float, Predictor] | None = None,
    cfg: OrbcommFrontendConfig | None = None,
) -> list[ChannelResult]:
    """Track the LRPT carriers at ``channels_hz`` (offsets from the tuned centre)."""
    return process_source(
        src,
        duration_s,
        cfg or meteor_config(),
        channels_hz=channels_hz,
        predict=predict,
        constellation="meteor",
    )
