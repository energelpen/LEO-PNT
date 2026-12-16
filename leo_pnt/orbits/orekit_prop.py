"""Optional Orekit (Java, via orekit-jpype) numerical propagation, used to verify our own models.

Install: ``pip install -e .[orekit]`` (orekit-jpype + jdk4py, a bundled Java runtime) and put the
official ``orekit-data.zip`` (https://gitlab.orekit.org/orekit/orekit-data) in ``data/orekit/``
(git-ignored). Nothing else in the package imports this module, so Orekit stays optional.

Used for:
* :func:`walker_vs_orekit` -- our two-body + J2 secular Walker propagator (``orbits/walker.py``)
  against an Orekit numerical propagator (Holmes-Featherstone gravity field, optional drag-free),
  started from the same *mean* elements converted to osculating with Brouwer-Lyddane.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from leo_pnt.core.constants import SECONDS_PER_DAY
from leo_pnt.core.time import TimeScale, TimeTag, UtcGrid
from leo_pnt.orbits.walker import CircularElements, WalkerConstellation, WalkerShell

F64 = NDArray[np.float64]
_STARTED = False


def start(data_zip: Path) -> None:
    """Start the JVM (bundled jdk4py runtime unless JAVA_HOME is set) and load Orekit data."""
    global _STARTED
    if _STARTED:
        return
    if "JAVA_HOME" not in os.environ:
        import jdk4py

        os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
    import orekit_jpype  # type: ignore[import-untyped,import-not-found,unused-ignore]

    orekit_jpype.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data  # type: ignore[import-untyped,import-not-found,unused-ignore]

    if not data_zip.exists():
        raise FileNotFoundError(f"Orekit data not found: {data_zip} (see module docstring)")
    setup_orekit_data(str(data_zip), from_pip_library=False)
    _STARTED = True


def _absdate(t: TimeTag) -> Any:
    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    jd, fr = t.to_scale(TimeScale.UTC).jd_split()
    sec = (jd - 2451545.0 + fr) * SECONDS_PER_DAY  # seconds since J2000.0 (12:00 UTC scale)
    j2000_utc = AbsoluteDate(2000, 1, 1, 12, 0, 0.0, TimeScalesFactory.getUTC())
    return j2000_utc.shiftedBy(float(sec))


def numerical_itrs(
    el: CircularElements, epoch: TimeTag, grid: UtcGrid, degree: int = 10, mean_elements: bool = True
) -> tuple[F64, F64]:
    """Propagate one circular orbit numerically; ITRF position/velocity (n_time, 3)."""
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import KeplerianOrbit, OrbitType, PositionAngleType
    from org.orekit.propagation import PropagationType, SpacecraftState
    from org.orekit.propagation.analytical import BrouwerLyddanePropagator
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.utils import Constants, IERSConventions

    # our Walker angles live in the true-of-date (TEME-like) frame of each date; TOD is the
    # closest Orekit frame for the initial state
    tod = FramesFactory.getTOD(IERSConventions.IERS_2010, True)
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    d0 = _absdate(epoch)
    mu = Constants.WGS84_EARTH_MU
    orbit = KeplerianOrbit(
        el.a_m, 1e-9, el.inc_rad, 0.0, el.raan_rad, el.arglat_rad, PositionAngleType.MEAN, tod, d0, mu
    )
    if mean_elements:
        prov = GravityFieldFactory.getUnnormalizedProvider(5, 0)
        bl = BrouwerLyddanePropagator(orbit, prov, PropagationType.MEAN, 0.0)
        state0 = bl.propagate(d0)
    else:
        state0 = SpacecraftState(orbit)
    integ = DormandPrince853Integrator(1e-3, 300.0, 1e-3, 1e-9)
    prop = NumericalPropagator(integ)
    prop.setOrbitType(OrbitType.CARTESIAN)
    prop.setInitialState(SpacecraftState(OrbitType.CARTESIAN.convertType(state0.getOrbit())))
    prop.addForceModel(
        HolmesFeatherstoneAttractionModel(itrf, GravityFieldFactory.getNormalizedProvider(degree, degree))
    )
    g0 = _absdate(grid.start)
    pos = np.empty((len(grid), 3))
    vel = np.empty((len(grid), 3))
    for k in range(len(grid)):
        pv = prop.propagate(g0.shiftedBy(float(grid.t_s[k]))).getPVCoordinates(itrf)
        p, v = pv.getPosition(), pv.getVelocity()
        pos[k] = (p.getX(), p.getY(), p.getZ())
        vel[k] = (v.getX(), v.getY(), v.getZ())
    return pos, vel


def ric_errors(ref_p: F64, ref_v: F64, p: F64) -> F64:
    """(n, 3) radial / in-track / cross-track components of ``p - ref_p`` [m]."""
    r = ref_p / np.linalg.norm(ref_p, axis=-1, keepdims=True)
    c = np.cross(ref_p, ref_v)
    c /= np.linalg.norm(c, axis=-1, keepdims=True)
    i = np.cross(c, r)
    d = p - ref_p
    return np.stack([np.sum(d * r, -1), np.sum(d * i, -1), np.sum(d * c, -1)], -1)


def walker_vs_orekit(
    shell: WalkerShell, epoch: TimeTag, days: float, step_s: float, n_sats: int = 3, degree: int = 10
) -> dict[str, Any]:
    """RIC difference statistics between ``walker.py`` and Orekit for a few satellites of a shell.

    Orekit is the reference (numerical, degree x order gravity field, no drag/SRP/third body)."""
    wc = WalkerConstellation.from_shells([shell], epoch)
    grid = UtcGrid.build(epoch, days * SECONDS_PER_DAY, step_s)
    wp, _wv = wc.itrs(grid)
    els = wc._elements
    pick = np.linspace(0, len(els) - 1, n_sats).astype(int)
    out: dict[str, Any] = {"shell": shell.label, "days": days, "step_s": step_s, "gravity_degree": degree}
    sats = []
    t_d = (np.arange(len(grid)) * step_s) / SECONDS_PER_DAY
    for k in pick:
        op, ov = numerical_itrs(els[k], epoch, grid, degree)
        ric = ric_errors(op, ov, wp[k])
        tot = np.linalg.norm(ric, axis=-1)
        # secular trend of the in-track error (m/day): mean-motion mismatch
        slope = float(np.polyfit(t_d, ric[:, 1], 1)[0])
        sats.append(
            {
                "sat": wc.sat_ids[k],
                "rms_ric_m": [float(x) for x in np.sqrt(np.mean(ric**2, axis=0))],
                "max_total_m": float(np.max(tot)),
                "total_after_1h_m": float(tot[min(len(tot) - 1, int(3600 / step_s))]),
                "total_after_1d_m": float(tot[min(len(tot) - 1, int(SECONDS_PER_DAY / step_s))]),
                "final_total_m": float(tot[-1]),
                "intrack_drift_m_per_day": slope,
                "angle_after_1d_deg": math.degrees(
                    float(tot[min(len(tot) - 1, int(SECONDS_PER_DAY / step_s))])
                    / float(np.linalg.norm(op[0]))
                ),
                "series_t_days": t_d.tolist(),
                "series_total_km": (tot / 1e3).tolist(),
            }
        )
    out["sats"] = sats
    return out
