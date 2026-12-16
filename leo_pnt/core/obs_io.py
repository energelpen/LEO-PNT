"""Lossless CSV I/O for :class:`~leo_pnt.core.types.Observation` lists.

Times are stored as integer MJD + seconds of day in their own scale (so no precision is lost to
ISO text), plus an ISO column for humans. ``meta`` is stored as compact JSON.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

from leo_pnt.core.time import TimeScale, TimeTag
from leo_pnt.core.types import Observation, ObsKind

COLUMNS = [
    "t_rx_utc",
    "mjd",
    "sod",
    "scale",
    "t_sigma_s",
    "sat_id",
    "constellation",
    "kind",
    "value",
    "sigma",
    "carrier_hz",
    "frontend_id",
    "cn0_dbhz",
    "meta",
]


def write_observations_csv(obs: Iterable[Observation], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for o in obs:
            t = o.t_rx
            w.writerow(
                [
                    t.iso(),
                    t.mjd,
                    repr(float(t.sod)),
                    t.scale.value,
                    repr(float(t.sigma_s)),
                    o.sat_id,
                    o.constellation,
                    o.kind.value,
                    repr(float(o.value)),
                    repr(float(o.sigma)),
                    repr(float(o.carrier_hz)),
                    o.frontend_id,
                    "" if o.cn0_dbhz is None else repr(float(o.cn0_dbhz)),
                    json.dumps(dict(o.meta), separators=(",", ":")),
                ]
            )
            n += 1
    return n


def read_observations_csv(path: str | Path) -> list[Observation]:
    out: list[Observation] = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = TimeTag(int(row["mjd"]), float(row["sod"]), TimeScale(row["scale"]), float(row["t_sigma_s"]))
            out.append(
                Observation(
                    t,
                    row["sat_id"],
                    row["constellation"],
                    ObsKind(row["kind"]),
                    float(row["value"]),
                    float(row["sigma"]),
                    float(row["carrier_hz"]),
                    row["frontend_id"],
                    None if row["cn0_dbhz"] == "" else float(row["cn0_dbhz"]),
                    json.loads(row["meta"]) if row["meta"] else {},
                )
            )
    return out
