"""TLE parsing, CelesTrak fetching and an on-disk cache with epoch/age tracking.

Cache layout (``data/tle/`` by default, git-ignored)::

    <group>.tle   raw 3-line TLE text as served
    <group>.json  metadata: url, fetched_at (UTC ISO), count, sha256

CelesTrak updates GP data about every 2 hours and asks clients not to download the same
data more often, so a cached file younger than ``max_age_hours`` (default 2) is reused.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from leo_pnt.core.constants import MJD_OFFSET, SECONDS_PER_DAY
from leo_pnt.core.time import TimeScale, TimeTag

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
USER_AGENT = "leo-pnt/0.1 (open-source research receiver)"


class TleError(ValueError):
    pass


@dataclass(frozen=True)
class TleRecord:
    """One two-line element set. ``epoch`` is UTC (per the TLE convention)."""

    name: str
    line1: str
    line2: str
    norad_id: int
    epoch: TimeTag

    def age_days(self, at: TimeTag) -> float:
        """Age of the element set at epoch ``at`` [days] (negative if ``at`` precedes it)."""
        return at.seconds_since(self.epoch) / SECONDS_PER_DAY

    def satrec(self) -> Any:
        from sgp4.api import Satrec

        return Satrec.twoline2rv(self.line1, self.line2)


def _checksum_ok(line: str) -> bool:
    if len(line) < 69 or not line[68].isdigit():
        return False
    s = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return s % 10 == int(line[68])


def parse_tle_text(text: str, verify_checksum: bool = True) -> list[TleRecord]:
    """Parse 2-line or 3-line (name + 2 lines) TLE text."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out: list[TleRecord] = []
    i = 0
    while i < len(lines):
        name = ""
        if not lines[i].startswith("1 "):
            name = lines[i][2:].strip() if lines[i].startswith("0 ") else lines[i].strip()
            i += 1
        if i + 1 >= len(lines):
            raise TleError(f"truncated TLE near line {i}")
        l1, l2 = lines[i], lines[i + 1]
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            raise TleError(f"malformed TLE near line {i}: {l1!r}")
        if verify_checksum and not (_checksum_ok(l1) and _checksum_ok(l2)):
            raise TleError(f"TLE checksum failure for {name or l1[2:7]}")
        out.append(_record(name, l1, l2))
        i += 2
    return out


def _record(name: str, l1: str, l2: str) -> TleRecord:
    from sgp4.api import Satrec

    sat = Satrec.twoline2rv(l1, l2)
    jd = float(sat.jdsatepoch) + float(sat.jdsatepochF)
    mjd_f = jd - MJD_OFFSET
    mjd = int(mjd_f // 1)
    sod = (float(sat.jdsatepoch) - MJD_OFFSET - mjd + float(sat.jdsatepochF)) * SECONDS_PER_DAY
    norad = int(sat.satnum)
    return TleRecord(name or f"NORAD {norad}", l1, l2, norad, TimeTag(mjd, sod, TimeScale.UTC))


def filter_records(records: Iterable[TleRecord], name_prefix: str | None) -> list[TleRecord]:
    return [r for r in records if name_prefix is None or r.name.startswith(name_prefix)]


@dataclass(frozen=True)
class CacheEntry:
    records: list[TleRecord]
    fetched_at: TimeTag
    url: str
    path: Path
    from_cache: bool


Fetcher = Callable[[str], str]


def _http_get(url: str) -> str:
    import httpx

    resp = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.text


class TleCache:
    """CelesTrak GP fetcher with an on-disk cache."""

    def __init__(self, cache_dir: str | Path = "data/tle", fetcher: Fetcher | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self._fetch = fetcher or _http_get

    @staticmethod
    def group_url(group: str) -> str:
        return f"{CELESTRAK_GP_URL}?GROUP={group}&FORMAT=tle"

    def paths(self, group: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{group}.tle", self.cache_dir / f"{group}.json"

    def load(self, group: str) -> CacheEntry | None:
        tle_p, meta_p = self.paths(group)
        if not (tle_p.exists() and meta_p.exists()):
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        return CacheEntry(
            parse_tle_text(tle_p.read_text(encoding="utf-8")),
            TimeTag.from_iso(meta["fetched_at"]),
            meta["url"],
            tle_p,
            True,
        )

    def get(
        self,
        group: str,
        max_age_hours: float = 2.0,
        force: bool = False,
        now: TimeTag | None = None,
    ) -> CacheEntry:
        """Return cached TLEs if fresh enough, else download and cache them."""
        now = now or TimeTag.now()
        cached = self.load(group)
        if cached is not None and not force and now.seconds_since(cached.fetched_at) < max_age_hours * 3600.0:
            return cached
        url = self.group_url(group)
        text = self._fetch(url)
        records = parse_tle_text(text)
        if not records:
            raise TleError(f"no TLEs returned for group {group!r}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tle_p, meta_p = self.paths(group)
        tle_p.write_text(text, encoding="utf-8")
        meta = {
            "url": url,
            "fetched_at": now.iso(),
            "count": len(records),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return CacheEntry(records, now, url, tle_p, False)


def load_tle_file(path: str | Path) -> list[TleRecord]:
    return parse_tle_text(Path(path).read_text(encoding="utf-8"))


def describe_ages(records: Iterable[TleRecord], at: TimeTag) -> dict[str, float]:
    ages = [r.age_days(at) for r in records]
    if not ages:
        return {}
    return {"min_days": min(ages), "max_days": max(ages), "mean_days": sum(ages) / len(ages)}


def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)
