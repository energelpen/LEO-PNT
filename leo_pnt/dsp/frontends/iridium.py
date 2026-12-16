"""Iridium burst front end: wraps the external ``iridium-extractor`` (gr-iridium, GPL).

gr-iridium is not vendored: it runs as a separate process on a recording (or live SDR) and writes
one ``RAW:`` line per detected burst. This module parses only what navigation needs:

    RAW: <source> <t_ms> <freq_hz> <field:...>* <confidence>% <level> <n_symbols> <bits>

- ``source`` (e.g. ``i-1765872000-t1``) carries the recording start as a Unix time,
- ``t_ms`` is the burst time from that start [ms], ``freq_hz`` the burst centre frequency,
- ``confidence``, ``level`` and ``n_symbols`` describe the detection.

**Receive-only / privacy:** the demodulated bits (the last field) are dropped as soon as a line
is split and are never stored, logged or returned. Nothing here decodes frame content. The field
layout follows the gr-iridium documentation and is listed as unverified until it is checked
against the installed version's real output (``PENDING HARDWARE`` in WEEK_08.md).

Iridium channels sit on a fixed grid, and the satellite Doppler at L-band (up to about +/-36 kHz)
is comparable to the channel spacing, so the transmit channel of a burst is ambiguous from its
frequency alone. :func:`assign_channel` resolves it with the TLE-predicted Doppler of the
associated satellite; the observation is then ``f_burst - f_channel``.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from leo_pnt.core.time import TimeScale, TimeTag
from leo_pnt.core.types import Observation, ObsKind

CHANNEL_SPACING_HZ = 1e7 / 240  # 41.667 kHz (unverified, see configs/constellations/iridium.yaml)
CHANNEL_BASE_HZ = 1616.0e6 + CHANNEL_SPACING_HZ / 2


@dataclass(frozen=True)
class Burst:
    """One detected burst: only time, frequency and detection quality (no content)."""

    start_unix_s: float
    t_ms: float
    freq_hz: float
    confidence_pct: float
    level: float
    n_symbols: int

    @property
    def t_unix_s(self) -> float:
        return self.start_unix_s + self.t_ms / 1000.0


def parse_raw_line(line: str) -> Burst | None:
    """Parse one ``RAW:`` line; returns ``None`` for anything else. The bits are discarded."""
    if not line.startswith("RAW:"):
        return None
    tok = line.split()
    if len(tok) < 8:
        return None
    tok = tok[:-1]  # drop the demodulated bits immediately
    src = tok[1]
    try:
        start = float(src.split("-")[1])
        t_ms = float(tok[2])
        freq = float(tok[3])
    except (IndexError, ValueError):
        return None
    conf = level = math.nan
    n_sym = -1
    rest = [t for t in tok[4:] if ":" not in t]
    for t in rest:
        if t.endswith("%"):
            conf = float(t[:-1])
    nums = [t for t in rest if not t.endswith("%")]
    if len(nums) >= 2:
        level = float(nums[0])
        n_sym = int(float(nums[1]))
    return Burst(start, t_ms, freq, conf, level, n_sym)


def parse_raw(lines: Iterable[str], min_confidence: float = 90.0) -> Iterator[Burst]:
    for ln in lines:
        b = parse_raw_line(ln)
        if b is not None and not (b.confidence_pct < min_confidence):
            yield b


def unix_to_timetag(u: float) -> TimeTag:
    """UTC TimeTag from Unix seconds (gr-iridium timestamps are Unix-based, no leap seconds)."""
    day = math.floor(u / 86400.0)
    return TimeTag(40587 + int(day), u - day * 86400.0, TimeScale.UTC)


def assign_channel(
    freq_hz: float,
    predicted_doppler_hz: float,
    spacing_hz: float = CHANNEL_SPACING_HZ,
    base_hz: float = CHANNEL_BASE_HZ,
) -> tuple[int, float, float]:
    """(channel index, channel frequency, residual Doppler) given the TLE-predicted Doppler.

    The predicted Doppler must be within half a channel spacing of the truth (TLE + oscillator
    errors are far smaller than 20 kHz)."""
    k = round((freq_hz - predicted_doppler_hz - base_hz) / spacing_hz)
    f_ch = base_hz + k * spacing_hz
    return int(k), f_ch, freq_hz - f_ch


def burst_observation(
    b: Burst,
    sat_id: str,
    predicted_doppler_hz: float,
    sigma_hz: float,
    frontend: str = "lband-sdr",
) -> Observation:
    """DOPPLER observation of one associated burst (the channel resolved by the TLE prediction)."""
    k, f_ch, dop = assign_channel(b.freq_hz, predicted_doppler_hz)
    t = unix_to_timetag(b.t_unix_s)
    meta = {"channel": k, "confidence_pct": b.confidence_pct, "n_symbols": b.n_symbols}
    return Observation(t, sat_id, "iridium", ObsKind.DOPPLER, dop, sigma_hz, f_ch, frontend, None, meta)


def run_extractor(recording: Path, args: list[str], exe: str = "iridium-extractor") -> Iterator[Burst]:
    """Run gr-iridium on a recording and stream the parsed bursts (bits never leave the pipe)."""
    proc = subprocess.Popen([exe, *args, str(recording)], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    try:
        yield from parse_raw(proc.stdout)
    finally:
        proc.stdout.close()
        proc.wait()
