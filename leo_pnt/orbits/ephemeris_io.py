"""Tabulated ephemeris I/O: CCSDS OEM (KVN), CSV and MATLAB ``.mat``.

All formats map to :class:`TabulatedEphemeris` (one object, UTC epochs, explicit frame), which
implements the ``EphemerisSet`` protocol via Lagrange interpolation. OEM follows CCSDS 502.0-B-3
KVN layout (positions in km, velocities in km/s); only ``TIME_SYSTEM = UTC`` and the frames
ITRF / TEME are supported for ECEF output (others are read but refused by :meth:`itrs`).
"""

from __future__ import annotations

import csv
import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import SECONDS_PER_DAY
from leo_pnt.core.frames import teme_to_itrs
from leo_pnt.core.time import TimeScale, TimeTag, UtcGrid
from leo_pnt.core.types import EphemerisSource, Frame
from leo_pnt.orbits.interpolate import lagrange

F64 = NDArray[np.float64]

_OEM_FRAMES = {
    "ITRF": Frame.ITRS,
    "ITRS": Frame.ITRS,
    "TEME": Frame.TEME,
    "GCRF": Frame.GCRS,
    "EME2000": Frame.GCRS,
}
_FRAME_TO_OEM = {Frame.ITRS: "ITRF", Frame.TEME: "TEME", Frame.GCRS: "GCRF"}


@dataclass(frozen=True)
class TabulatedEphemeris:
    """One satellite's tabulated states (UTC epochs) in ``frame``."""

    object_name: str
    object_id: str
    frame: Frame
    start: TimeTag  # UTC
    t_s: F64  # seconds since start, (N,)
    pos_m: F64  # (N, 3)
    vel_mps: F64  # (N, 3)
    interp_order: int = 8

    def __post_init__(self) -> None:
        if self.pos_m.shape != (self.t_s.size, 3) or self.vel_mps.shape != (self.t_s.size, 3):
            raise ValueError("pos/vel must be (N, 3) matching t_s")

    # EphemerisSet protocol (single satellite) -------------------------------------------
    @property
    def sat_ids(self) -> tuple[str, ...]:
        return (self.object_name,)

    @property
    def source(self) -> EphemerisSource:
        return EphemerisSource.TABULATED

    def offsets(self, grid: UtcGrid) -> F64:
        jd0, fr0 = self.start.jd_split()
        return ((grid.jd - jd0) + (grid.fr - fr0)) * SECONDS_PER_DAY

    def interpolate(self, dt_s: F64) -> tuple[F64, F64]:
        return (
            lagrange(self.t_s, self.pos_m, dt_s, self.interp_order),
            lagrange(self.t_s, self.vel_mps, dt_s, self.interp_order),
        )

    def itrs(self, grid: UtcGrid) -> tuple[F64, F64]:
        p, v = self.interpolate(self.offsets(grid))
        if self.frame is Frame.TEME:
            t = grid.to_skyfield()
            p, v = teme_to_itrs(p, v, t.whole, t.ut1_fraction)
        elif self.frame is not Frame.ITRS:
            raise NotImplementedError(f"ECEF conversion from {self.frame} not supported")
        return p[None], v[None]

    def epochs(self) -> list[TimeTag]:
        return [self.start.add_seconds(float(x)) for x in self.t_s]


def _parse_epoch(text: str) -> TimeTag:
    t = text.strip()
    if "T" in t and len(t.split("T")[0]) == 8 and "-" in t:  # YYYY-DDDThh:mm:ss
        y, doy = t.split("T")[0].split("-")
        d = _dt.date(int(y), 1, 1) + _dt.timedelta(days=int(doy) - 1)
        t = d.isoformat() + "T" + t.split("T")[1]
    return TimeTag.from_iso(t)


def read_oem(path: str | Path) -> list[TabulatedEphemeris]:
    """Read every segment of a CCSDS OEM (KVN) file."""
    segs: list[TabulatedEphemeris] = []
    meta: dict[str, str] = {}
    rows: list[tuple[TimeTag, list[float]]] = []
    in_meta = in_cov = False

    def flush() -> None:
        if rows:
            if meta.get("TIME_SYSTEM", "UTC") != "UTC":
                raise ValueError("only TIME_SYSTEM = UTC is supported")
            frame = _OEM_FRAMES.get(meta.get("REF_FRAME", ""))
            if frame is None:
                raise ValueError(f"unsupported REF_FRAME {meta.get('REF_FRAME')}")
            t0 = rows[0][0]
            t = np.array([r[0].seconds_since(t0) for r in rows])
            arr = np.array([r[1] for r in rows]) * 1e3
            segs.append(
                TabulatedEphemeris(
                    meta.get("OBJECT_NAME", ""),
                    meta.get("OBJECT_ID", ""),
                    frame,
                    t0,
                    t,
                    arr[:, :3],
                    arr[:, 3:6],
                )
            )
        rows.clear()

    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("COMMENT"):
            continue
        if line == "META_START":
            flush()
            meta, in_meta = {}, True
            continue
        if line == "META_STOP":
            in_meta = False
            continue
        if line == "COVARIANCE_START":
            in_cov = True
            continue
        if line == "COVARIANCE_STOP":
            in_cov = False
            continue
        if in_cov:
            continue
        if in_meta or ("=" in line and not line[0].isdigit()):
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
            continue
        parts = line.split()
        rows.append((_parse_epoch(parts[0]), [float(x) for x in parts[1:7]]))
    flush()
    return segs


def write_oem(path: str | Path, ephs: list[TabulatedEphemeris], originator: str = "LEO-PNT") -> None:
    out = [
        "CCSDS_OEM_VERS = 2.0",
        f"CREATION_DATE = {TimeTag.now().iso()[:-1]}",
        f"ORIGINATOR = {originator}",
    ]
    for e in ephs:
        epochs = e.epochs()
        out += [
            "",
            "META_START",
            f"OBJECT_NAME = {e.object_name}",
            f"OBJECT_ID = {e.object_id}",
            "CENTER_NAME = EARTH",
            f"REF_FRAME = {_FRAME_TO_OEM[e.frame]}",
            "TIME_SYSTEM = UTC",
            f"START_TIME = {epochs[0].iso()[:-1]}",
            f"STOP_TIME = {epochs[-1].iso()[:-1]}",
            "META_STOP",
            "",
        ]
        for tt, p, v in zip(epochs, e.pos_m / 1e3, e.vel_mps / 1e3, strict=True):
            iso = tt.to_datetime().isoformat(timespec="microseconds").replace("+00:00", "")
            out.append(f"{iso} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


_CSV_COLS = ["time_utc", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps"]


def write_csv(path: str | Path, e: TabulatedEphemeris) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        f.write(f"# object={e.object_name} id={e.object_id} frame={e.frame.value} time_scale=UTC\n")
        w = csv.writer(f)
        w.writerow(_CSV_COLS)
        for tt, p, v in zip(e.epochs(), e.pos_m, e.vel_mps, strict=True):
            iso = tt.to_datetime().isoformat(timespec="microseconds").replace("+00:00", "Z")
            w.writerow([iso, *(f"{x:.6f}" for x in p), *(f"{x:.9f}" for x in v)])


def read_csv(path: str | Path, frame: Frame | None = None, object_name: str = "") -> TabulatedEphemeris:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header_meta: dict[str, str] = {}
    if lines and lines[0].startswith("#"):
        header_meta = dict(kv.split("=", 1) for kv in lines[0][1:].split() if "=" in kv)
        lines = lines[1:]
    if header_meta.get("time_scale", "UTC") != "UTC":
        raise ValueError("only UTC CSV epochs are supported")
    rd = csv.DictReader(lines)
    rows = list(rd)
    t0 = TimeTag.from_iso(rows[0]["time_utc"])
    t = np.array([TimeTag.from_iso(r["time_utc"]).seconds_since(t0) for r in rows])
    p = np.array([[float(r[c]) for c in _CSV_COLS[1:4]] for r in rows])
    v = np.array([[float(r[c]) for c in _CSV_COLS[4:7]] for r in rows])
    fr = frame or Frame(header_meta.get("frame", "ITRS"))
    return TabulatedEphemeris(
        object_name or header_meta.get("object", ""), header_meta.get("id", ""), fr, t0, t, p, v
    )


def write_mat(path: str | Path, e: TabulatedEphemeris) -> None:
    """MATLAB/Octave file with ``t_s``, ``pos_m``, ``vel_mps`` and metadata strings."""
    from scipy.io import savemat

    savemat(
        str(path),
        {
            "t_s": e.t_s,
            "pos_m": e.pos_m,
            "vel_mps": e.vel_mps,
            "start_utc": e.start.iso(),
            "frame": e.frame.value,
            "object_name": e.object_name,
            "object_id": e.object_id,
        },
    )


def read_mat(
    path: str | Path,
    t_key: str = "t_s",
    pos_key: str = "pos_m",
    vel_key: str = "vel_mps",
    start_utc: str | None = None,
    frame: Frame | None = None,
) -> TabulatedEphemeris:
    """Read a ``.mat`` ephemeris (keys configurable for files produced by other tools)."""
    from scipy.io import loadmat

    m = loadmat(str(path))

    def _s(key: str, default: str) -> str:
        if key not in m:
            return default
        return str(np.asarray(m[key]).ravel()[0])

    start = start_utc or _s("start_utc", "")
    if not start:
        raise ValueError("start epoch missing: pass start_utc")
    t = np.asarray(m[t_key], dtype=np.float64).ravel()
    p = np.asarray(m[pos_key], dtype=np.float64).reshape(-1, 3)
    v = np.asarray(m[vel_key], dtype=np.float64).reshape(-1, 3)
    fr = frame or Frame(_s("frame", "ITRS"))
    tag = TimeTag.from_iso(start).to_scale(TimeScale.UTC)
    return TabulatedEphemeris(_s("object_name", ""), _s("object_id", ""), fr, tag, t, p, v)


def from_ephemeris_set(eph: object, index: int, grid: UtcGrid) -> TabulatedEphemeris:
    """Tabulate satellite ``index`` of an ``EphemerisSet`` on ``grid`` (ITRS)."""
    from leo_pnt.orbits.provider import EphemerisSet

    if not isinstance(eph, EphemerisSet):
        raise TypeError("not an EphemerisSet")
    p, v = eph.itrs(grid)
    return TabulatedEphemeris(
        eph.sat_ids[index], str(index), Frame.ITRS, grid.start, grid.offsets_s(), p[index], v[index]
    )
