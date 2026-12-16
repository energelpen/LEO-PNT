"""GNSS as a measurement source (brief Section 16).

- RINEX 3 navigation (GPS ``G`` and Galileo ``E`` Keplerian records) -> broadcast ephemeris ->
  ECEF :class:`~leo_pnt.core.types.SatState` / ``EphemerisSet`` (IS-GPS-200 Table 20-IV;
  Galileo OS-SIS-ICD uses the same algorithm with its own GM).
- u-blox ``UBX-RXM-RAWX`` raw measurements (via ``pyubx2``) -> :class:`Observation` objects.
- RINEX 3 observation files (via ``georinex``, optional) -> :class:`Observation` objects.

GLONASS (state-vector ephemeris) and BeiDou GEO satellites are not supported yet.
Receive-only: only measurement and ephemeris fields are read.
"""

from __future__ import annotations

import datetime as _dt
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import SECONDS_PER_DAY, SECONDS_PER_WEEK
from leo_pnt.core.time import TimeScale, TimeTag, UtcGrid
from leo_pnt.core.types import EphemerisSource, Frame, Observation, ObsKind, SatState

F64 = NDArray[np.float64]

GPS_MU = 3.986005e14
GAL_MU = 3.986004418e14
OMEGA_E_GPS = 7.2921151467e-5
F_REL = -4.442807633e-10  # s/m^0.5
SPEED_OF_LIGHT = 299_792_458.0

L1_HZ = 1575.42e6
L2_HZ = 1227.60e6
L5_HZ = 1176.45e6
B1I_HZ = 1561.098e6

#: u-blox gnssId -> (system letter, name)
UBX_GNSS = {
    0: ("G", "GPS"),
    1: ("S", "SBAS"),
    2: ("E", "Galileo"),
    3: ("C", "BeiDou"),
    5: ("J", "QZSS"),
    6: ("R", "GLONASS"),
}


@dataclass(frozen=True)
class KeplerEphemeris:
    """GPS/Galileo broadcast ephemeris (SI units, radians, seconds of GNSS week)."""

    sv: str  # e.g. "G05"
    toc: TimeTag  # clock reference epoch, GPS scale
    af0: float
    af1: float
    af2: float
    iode: float
    crs: float
    delta_n: float
    m0: float
    cuc: float
    e: float
    cus: float
    sqrt_a: float
    toe_sow: float
    cic: float
    omega0: float
    cis: float
    i0: float
    crc: float
    omega: float
    omega_dot: float
    idot: float
    week: int  # GPS week of toe (Galileo week is converted to GPS week numbering)
    health: float
    tgd: float

    @property
    def mu(self) -> float:
        return GAL_MU if self.sv.startswith("E") else GPS_MU

    @property
    def toe(self) -> TimeTag:
        return TimeTag.from_gps_week_tow(self.week, self.toe_sow)

    def _tk(self, t_gps_s: F64) -> F64:
        """Seconds since toe; ``t_gps_s`` is seconds since the GPS epoch."""
        return t_gps_s - (self.week * SECONDS_PER_WEEK + self.toe_sow)

    def position(self, t_gps_s: F64) -> tuple[F64, F64]:
        """ECEF position [m] at GPS time (seconds since GPS epoch) and eccentric anomaly."""
        tk = self._tk(np.asarray(t_gps_s, dtype=np.float64))
        a = self.sqrt_a**2
        n = math.sqrt(self.mu / a**3) + self.delta_n
        m = self.m0 + n * tk
        e_anom = m.copy()
        for _ in range(30):
            e_anom = m + self.e * np.sin(e_anom)
        nu = np.arctan2(math.sqrt(1 - self.e**2) * np.sin(e_anom), np.cos(e_anom) - self.e)
        phi = nu + self.omega
        s2, c2 = np.sin(2 * phi), np.cos(2 * phi)
        u = phi + self.cus * s2 + self.cuc * c2
        r = a * (1 - self.e * np.cos(e_anom)) + self.crs * s2 + self.crc * c2
        inc = self.i0 + self.cis * s2 + self.cic * c2 + self.idot * tk
        xp, yp = r * np.cos(u), r * np.sin(u)
        om = self.omega0 + (self.omega_dot - OMEGA_E_GPS) * tk - OMEGA_E_GPS * self.toe_sow
        x = xp * np.cos(om) - yp * np.cos(inc) * np.sin(om)
        y = xp * np.sin(om) + yp * np.cos(inc) * np.cos(om)
        z = yp * np.sin(inc)
        return np.stack([x, y, z], axis=-1), e_anom

    def state(self, t_gps_s: F64) -> tuple[F64, F64]:
        """ECEF position [m] and velocity [m/s] (velocity by +-0.5 s central difference)."""
        t = np.asarray(t_gps_s, dtype=np.float64)
        p, _ = self.position(t)
        v = (self.position(t + 0.5)[0] - self.position(t - 0.5)[0]) / 1.0
        return p, v

    def clock_bias_s(self, t_gps_s: F64, single_freq_l1: bool = True) -> F64:
        """Satellite clock offset [s] incl. relativistic term (and -TGD for L1-only users)."""
        t = np.asarray(t_gps_s, dtype=np.float64)
        toc = (self.toc.mjd - 44244) * SECONDS_PER_DAY + self.toc.sod
        dt = t - toc
        _, e_anom = self.position(t)
        out = self.af0 + self.af1 * dt + self.af2 * dt**2 + F_REL * self.e * self.sqrt_a * np.sin(e_anom)
        out = out - self.tgd if single_freq_l1 else out
        return np.asarray(out, dtype=np.float64)

    def sat_state(self, t: TimeTag) -> SatState:
        g = gps_seconds(t)
        p, v = self.state(np.array([g]))
        return SatState(
            self.sv, t, Frame.ITRS, p[0], v[0], EphemerisSource.BROADCAST, meta={"toe": self.toe.iso()}
        )


def gps_seconds(t: TimeTag) -> float:
    """Seconds since the GPS epoch (1980-01-06) in GPS time."""
    g = t.to_scale(TimeScale.GPS)
    return (g.mjd - 44244) * SECONDS_PER_DAY + g.sod


def _f(s: str) -> float:
    s = s.strip().replace("D", "E").replace("d", "e")
    return float(s) if s else 0.0


def _fields(line: str, first: int) -> list[float]:
    return [_f(line[first + 19 * k : first + 19 * (k + 1)]) for k in range(4)]


def read_rinex3_nav(path: str | Path, systems: str = "GE") -> list[KeplerEphemeris]:
    """Parse GPS/Galileo records from a RINEX 3.0x navigation file."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    while i < len(lines) and "END OF HEADER" not in lines[i]:
        i += 1
    i += 1
    out: list[KeplerEphemeris] = []
    n_lines = {"G": 8, "E": 8, "C": 8, "J": 8, "R": 4, "S": 4, "I": 8}
    while i < len(lines):
        head = lines[i]
        sysc = head[:1]
        nl = n_lines.get(sysc, 8)
        if sysc not in systems:
            i += nl
            continue
        rec = lines[i : i + nl]
        i += nl
        if len(rec) < 8:
            break
        y, mo, d, h, mi, se = (
            int(head[4:8]),
            int(head[9:11]),
            int(head[12:14]),
            int(head[15:17]),
            int(head[18:20]),
            int(head[21:23]),
        )
        af = [_f(head[23 + 19 * k : 23 + 19 * (k + 1)]) for k in range(3)]
        b = [_fields(rec[k], 4) for k in range(1, 8)]
        toc_tag = TimeTag.from_datetime(_dt.datetime(y, mo, d, h, mi, se, tzinfo=_dt.UTC))
        # RINEX toc is in the system time scale (GPST / GST, aligned); store as GPS scale.
        toc = TimeTag(toc_tag.mjd, toc_tag.sod, TimeScale.GPS)
        week = int(b[4][2])
        # Galileo week in RINEX 3 nav is already aligned to GPS week numbering.
        out.append(
            KeplerEphemeris(
                sv=head[:3].replace(" ", "0"),
                toc=toc,
                af0=af[0],
                af1=af[1],
                af2=af[2],
                iode=b[0][0],
                crs=b[0][1],
                delta_n=b[0][2],
                m0=b[0][3],
                cuc=b[1][0],
                e=b[1][1],
                cus=b[1][2],
                sqrt_a=b[1][3],
                toe_sow=b[2][0],
                cic=b[2][1],
                omega0=b[2][2],
                cis=b[2][3],
                i0=b[3][0],
                crc=b[3][1],
                omega=b[3][2],
                omega_dot=b[3][3],
                idot=b[4][0],
                week=week,
                health=b[5][1],
                tgd=b[5][2],
            )
        )
    return out


@dataclass(frozen=True)
class BroadcastEphemerisSet:
    """``EphemerisSet`` over GNSS broadcast ephemerides (latest record with toe <= t + 2 h)."""

    records: tuple[KeplerEphemeris, ...]
    svs: tuple[str, ...]

    @classmethod
    def from_records(
        cls, recs: Iterable[KeplerEphemeris], healthy_only: bool = True
    ) -> BroadcastEphemerisSet:
        rs = tuple(r for r in recs if not healthy_only or r.health == 0)
        return cls(rs, tuple(sorted({r.sv for r in rs})))

    @property
    def sat_ids(self) -> tuple[str, ...]:
        return self.svs

    @property
    def source(self) -> EphemerisSource:
        return EphemerisSource.BROADCAST

    def select(self, sv: str, t_gps_s: float) -> KeplerEphemeris:
        cands = [r for r in self.records if r.sv == sv]
        if not cands:
            raise KeyError(sv)
        return min(cands, key=lambda r: abs(t_gps_s - (r.week * SECONDS_PER_WEEK + r.toe_sow)))

    def itrs(self, grid: UtcGrid) -> tuple[F64, F64]:
        t0 = gps_seconds(grid.start)
        t = t0 + grid.offsets_s()
        mid = float(t[len(t) // 2])
        ps, vs = [], []
        for sv in self.svs:
            p, v = self.select(sv, mid).state(t)
            ps.append(p)
            vs.append(v)
        return np.stack(ps), np.stack(vs)

    def clock_bias_s(self, grid: UtcGrid) -> F64:
        t = gps_seconds(grid.start) + grid.offsets_s()
        mid = float(t[len(t) // 2])
        return np.stack([self.select(sv, mid).clock_bias_s(t) for sv in self.svs])


# ---- u-blox raw measurements ------------------------------------------------------------


def _carrier_for(gnss_id: int, sig_id: int, freq_id: int) -> float:
    if gnss_id == 6:  # GLONASS FDMA L1
        return 1602.0e6 + (freq_id - 7) * 0.5625e6
    if gnss_id == 3:
        return B1I_HZ
    if gnss_id in (0, 2, 5, 1):
        if gnss_id == 0 and sig_id in (3, 4):
            return L2_HZ
        if gnss_id == 2 and sig_id in (5, 6):
            return 1207.14e6
        return L1_HZ
    return L1_HZ


def rawx_to_observations(msg: Any, frontend_id: str = "gnss0") -> list[Observation]:
    """Convert one parsed ``UBX-RXM-RAWX`` message to observations (GPS time tags)."""
    t = TimeTag.from_gps_week_tow(int(msg.week), float(msg.rcvTow))
    out: list[Observation] = []
    for k in range(1, int(msg.numMeas) + 1):

        def g(name: str, k: int = k) -> Any:
            return getattr(msg, f"{name}_{k:02d}")

        gid = g("gnssId")
        gid_int = (
            gid if isinstance(gid, int) else next((i for i, v in UBX_GNSS.items() if v[1] == str(gid)), -1)
        )
        if gid_int not in UBX_GNSS:
            continue
        letter, name = UBX_GNSS[gid_int]
        sv = f"{letter}{int(g('svId')):02d}"
        sig = g("sigId")
        sig_int = sig if isinstance(sig, int) else 0
        carrier = _carrier_for(gid_int, sig_int, int(g("freqId")))
        cno = float(g("cno"))
        meta = {"locktime_ms": int(g("locktime")), "sigId": str(sig)}
        pr_sig = 0.01 * 2 ** int(g("prStd"))
        do_sig = 0.002 * 2 ** int(g("doStd"))
        cp_sig = 0.004 * max(int(g("cpStd")), 1)
        if int(g("prValid")):
            out.append(
                Observation(
                    t,
                    sv,
                    name,
                    ObsKind.PSEUDORANGE,
                    float(g("prMes")),
                    pr_sig,
                    carrier,
                    frontend_id,
                    cno,
                    meta,
                )
            )
        out.append(
            Observation(
                t, sv, name, ObsKind.DOPPLER, float(g("doMes")), do_sig, carrier, frontend_id, cno, meta
            )
        )
        if int(g("cpValid")):
            out.append(
                Observation(
                    t,
                    sv,
                    name,
                    ObsKind.CARRIER_PHASE,
                    float(g("cpMes")),
                    cp_sig,
                    carrier,
                    frontend_id,
                    cno,
                    meta,
                )
            )
    return out


def read_ubx_rawx(path: str | Path, frontend_id: str = "gnss0") -> Iterator[Observation]:
    """Stream observations from a UBX log (other message types are skipped)."""
    from pyubx2 import UBXReader

    with Path(path).open("rb") as f:
        for _raw, msg in UBXReader(f, protfilter=2):
            if msg is not None and getattr(msg, "identity", "") == "RXM-RAWX":
                yield from rawx_to_observations(msg, frontend_id)


def read_rinex3_obs(
    path: str | Path, systems: Sequence[str] = ("G", "E"), frontend_id: str = "gnss0"
) -> list[Observation]:
    """RINEX 3 observations (C1C pseudorange, D1C Doppler, L1C phase) via ``georinex``."""
    import georinex

    ds = georinex.load(str(path), use=set(systems))
    out: list[Observation] = []
    kinds = {
        "C1C": (ObsKind.PSEUDORANGE, 3.0),
        "D1C": (ObsKind.DOPPLER, 0.1),
        "L1C": (ObsKind.CARRIER_PHASE, 0.01),
    }
    times = ds.time.values
    for code, (kind, sigma) in kinds.items():
        if code not in ds:
            continue
        arr = ds[code].values  # (time, sv)
        for ti, tv in enumerate(times):
            ns = int(np.datetime64(tv, "ns").astype(np.int64))
            sec = ns / 1e9
            mjd = 40587 + int(sec // SECONDS_PER_DAY)
            tag = TimeTag(mjd, sec - (mjd - 40587) * SECONDS_PER_DAY, TimeScale.GPS)
            for si, sv in enumerate(ds.sv.values):
                val = arr[ti, si]
                if np.isfinite(val):
                    carrier = B1I_HZ if str(sv).startswith("C") else L1_HZ
                    out.append(
                        Observation(tag, str(sv), str(sv)[0], kind, float(val), sigma, carrier, frontend_id)
                    )
    return out
