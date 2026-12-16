"""SigMF recording I/O (brief Section 7: every recording is SigMF with full metadata).

Recordings are complex float32 (``cf32_le``). The metadata records sample rate, centre
frequency, the UTC start time (and how it was obtained), the receiver/antenna, and project
fields under the ``leo_pnt:`` extension namespace. Samples are read back in chunks through a
memory map so long passes never sit in memory. Recordings belong under ``data/`` (git-ignored).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.time import TimeTag

C64 = NDArray[np.complex64]
SIGMF_VERSION = "1.2.0"
EXT = "leo_pnt"


def _base(path: str | Path) -> Path:
    p = Path(path)
    if p.name.endswith(".sigmf-meta") or p.name.endswith(".sigmf-data"):
        p = p.with_name(p.name.rsplit(".", 1)[0])
    return p


@dataclass(frozen=True)
class SigMFInfo:
    data_path: Path
    meta_path: Path
    sample_rate_hz: float
    center_freq_hz: float
    start: TimeTag | None
    n_samples: int
    meta: dict[str, Any]

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate_hz


def write_sigmf(
    path: str | Path,
    samples: C64 | Iterable[C64],
    sample_rate_hz: float,
    center_freq_hz: float,
    start: TimeTag | None,
    *,
    description: str = "",
    hw: str = "",
    time_source: str = "unknown",
    extra: dict[str, Any] | None = None,
    annotations: list[dict[str, Any]] | None = None,
) -> SigMFInfo:
    """Write ``<path>.sigmf-data`` (cf32_le) and ``<path>.sigmf-meta``; ``samples`` may stream."""
    base = _base(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    data_path = base.with_name(base.name + ".sigmf-data")
    meta_path = base.with_name(base.name + ".sigmf-meta")
    chunks: Iterable[C64] = [samples] if isinstance(samples, np.ndarray) else samples
    sha = hashlib.sha512()
    n = 0
    with data_path.open("wb") as f:
        for c in chunks:
            b = np.ascontiguousarray(c, dtype="<c8").tobytes()
            sha.update(b)
            f.write(b)
            n += len(b) // 8
    capture: dict[str, Any] = {"core:sample_start": 0, "core:frequency": float(center_freq_hz)}
    if start is not None:
        capture["core:datetime"] = (
            start.to_datetime().isoformat(timespec="microseconds").replace("+00:00", "Z")
        )
    glob: dict[str, Any] = {
        "core:datatype": "cf32_le",
        "core:sample_rate": float(sample_rate_hz),
        "core:version": SIGMF_VERSION,
        "core:sha512": sha.hexdigest(),
        "core:recorder": "leo-pnt",
        "core:description": description,
        "core:extensions": [{"name": EXT, "version": "0.1.0", "optional": True}],
        f"{EXT}:time_source": time_source,
        f"{EXT}:receive_only": True,
    }
    if start is not None:
        glob[f"{EXT}:time_sigma_s"] = start.sigma_s
    if hw:
        glob["core:hw"] = hw
    for k, v in (extra or {}).items():
        glob[k if ":" in k else f"{EXT}:{k}"] = v
    meta = {"global": glob, "captures": [capture], "annotations": annotations or []}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return SigMFInfo(data_path, meta_path, float(sample_rate_hz), float(center_freq_hz), start, n, meta)


def read_sigmf_info(path: str | Path) -> SigMFInfo:
    base = _base(path)
    meta_path = base.with_name(base.name + ".sigmf-meta")
    data_path = base.with_name(base.name + ".sigmf-data")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    g = meta["global"]
    if g.get("core:datatype") != "cf32_le":
        raise ValueError(f"unsupported datatype {g.get('core:datatype')!r} (expected cf32_le)")
    cap = meta["captures"][0]
    start = None
    if "core:datetime" in cap:
        dt = _dt.datetime.fromisoformat(cap["core:datetime"].replace("Z", "+00:00"))
        start = TimeTag.from_datetime(dt, float(g.get(f"{EXT}:time_sigma_s", 0.0)))
    n = data_path.stat().st_size // 8
    return SigMFInfo(
        data_path, meta_path, float(g["core:sample_rate"]), float(cap["core:frequency"]), start, n, meta
    )


def verify_sha512(info: SigMFInfo) -> bool:
    want = info.meta["global"].get("core:sha512")
    if want is None:
        return False
    h = hashlib.sha512()
    with info.data_path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return bool(h.hexdigest() == want)


def iter_sigmf(path: str | Path, chunk_s: float = 1.0) -> Iterator[tuple[float, C64]]:
    """Yield (offset of the chunk start from the recording start [s], samples)."""
    info = read_sigmf_info(path)
    mm = np.memmap(info.data_path, dtype="<c8", mode="r")
    n_chunk = max(1, round(chunk_s * info.sample_rate_hz))
    for k in range(0, mm.size, n_chunk):
        yield k / info.sample_rate_hz, np.asarray(mm[k : k + n_chunk], dtype=np.complex64)
