"""Pass-driven capture scheduling (brief Section 7).

Predicted passes are padded, overlapping or near-adjacent windows are merged into one job (one
wideband recording can hold several Orbcomm satellites at once), and each job gets the tuned
centre frequency and sample rate of its band. ``leo-pnt capture --dry-run`` prints the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from leo_pnt.core.time import TimeTag
from leo_pnt.core.types import PassInfo


@dataclass
class CaptureJob:
    start: TimeTag
    stop: TimeTag
    center_freq_hz: float
    sample_rate_hz: float
    constellation: str
    sats: list[str] = field(default_factory=list)
    max_elevation_deg: float = 0.0

    @property
    def duration_s(self) -> float:
        return self.stop.seconds_since(self.start)

    def size_bytes(self) -> int:
        return int(self.duration_s * self.sample_rate_hz * 8)  # cf32

    def name(self) -> str:
        t = self.start.to_datetime().strftime("%Y%m%dT%H%M%SZ")
        return f"{self.constellation}_{t}"


def plan_captures(
    passes: list[PassInfo],
    center_freq_hz: float,
    sample_rate_hz: float,
    pad_s: float = 60.0,
    merge_gap_s: float = 120.0,
    min_max_elevation_deg: float = 0.0,
    max_job_s: float = 3600.0,
) -> list[CaptureJob]:
    """Merge padded passes into capture jobs (sorted by start)."""
    use = [p for p in passes if math.degrees(p.max_elevation_rad) >= min_max_elevation_deg]
    use.sort(key=lambda p: p.aos.to_datetime())
    jobs: list[CaptureJob] = []
    for p in use:
        s, e = p.aos.add_seconds(-pad_s), p.los.add_seconds(pad_s)
        el = math.degrees(p.max_elevation_rad)
        if jobs:
            j = jobs[-1]
            gap = s.seconds_since(j.stop)
            merged_len = max(e.seconds_since(j.start), j.duration_s)
            if gap <= merge_gap_s and merged_len <= max_job_s:
                if e.seconds_since(j.stop) > 0:
                    j.stop = e
                j.sats.append(p.sat_id)
                j.max_elevation_deg = max(j.max_elevation_deg, el)
                continue
        jobs.append(CaptureJob(s, e, center_freq_hz, sample_rate_hz, p.constellation, [p.sat_id], el))
    return jobs


def format_jobs(jobs: list[CaptureJob]) -> str:
    lines = [f"{'start (UTC)':24} {'stop (UTC)':24} {'dur[s]':>7} {'GB':>6} {'maxEl':>6}  satellites"]
    for j in jobs:
        lines.append(
            f"{j.start.iso():24} {j.stop.iso():24} {j.duration_s:7.0f} {j.size_bytes() / 1e9:6.2f} "
            f"{j.max_elevation_deg:6.1f}  {', '.join(j.sats)}"
        )
    total = sum(j.size_bytes() for j in jobs) / 1e9
    lines.append(f"# {len(jobs)} jobs, {total:.1f} GB at cf32")
    return "\n".join(lines) + "\n"
