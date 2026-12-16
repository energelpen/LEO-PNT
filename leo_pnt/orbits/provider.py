"""Ephemeris providers: anything that yields ECEF satellite states on a UTC grid.

Every orbit source (TLE/SGP4, Walker design, tabulated OEM/CSV/.mat, GNSS broadcast) implements
:class:`EphemerisSet`, so simulators and estimators do not care where an orbit came from.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.time import TimeTag, UtcGrid
from leo_pnt.core.types import EphemerisSource, Frame, SatState
from leo_pnt.orbits.tle import TleRecord

F64 = NDArray[np.float64]


@runtime_checkable
class EphemerisSet(Protocol):
    """A set of satellites with a known orbit source."""

    @property
    def sat_ids(self) -> tuple[str, ...]: ...

    @property
    def source(self) -> EphemerisSource: ...

    def itrs(self, grid: UtcGrid) -> tuple[F64, F64]:
        """ECEF/ITRS position [m] and velocity [m/s], each (n_sat, n_time, 3); NaN if invalid."""
        ...


def state_at(eph: EphemerisSet, index: int, t: TimeTag) -> SatState:
    grid = UtcGrid.build(t, 0.0, 1.0)
    p, v = eph.itrs(grid)
    return SatState(eph.sat_ids[index], grid.start, Frame.ITRS, p[index, 0], v[index, 0], eph.source)


@dataclass(frozen=True)
class TleEphemerisSet:
    """SGP4 propagation of TLEs."""

    records: tuple[TleRecord, ...]

    @classmethod
    def from_records(cls, records: Sequence[TleRecord]) -> TleEphemerisSet:
        return cls(tuple(records))

    @property
    def sat_ids(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.records)

    @property
    def source(self) -> EphemerisSource:
        return EphemerisSource.TLE_SGP4

    def itrs(self, grid: UtcGrid) -> tuple[F64, F64]:
        from leo_pnt.orbits.sgp4_prop import propagate_itrs

        res = propagate_itrs(self.records, grid)
        return res.pos_m, res.vel_mps


@dataclass(frozen=True)
class ConcatEphemerisSet:
    """Several ephemeris sets behind one index (e.g. truth for multi-constellation sims)."""

    parts: tuple[EphemerisSet, ...]

    @property
    def sat_ids(self) -> tuple[str, ...]:
        return tuple(s for p in self.parts for s in p.sat_ids)

    @property
    def source(self) -> EphemerisSource:
        return self.parts[0].source

    def itrs(self, grid: UtcGrid) -> tuple[F64, F64]:
        ps, vs = zip(*(p.itrs(grid) for p in self.parts), strict=True)
        return np.concatenate(ps, axis=0), np.concatenate(vs, axis=0)
