"""Pydantic models for YAML configs (constellations, sites).

Constellation facts must carry provenance: every config lists ``sources`` and a
``verified_on`` date, and any field that has not been checked against a source is
listed in ``unverified``.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from leo_pnt.core.types import GeodeticPosition, ObsKind

M = TypeVar("M", bound=BaseModel)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    title: str
    url: str
    note: str = ""


class FrequencyBand(_Strict):
    low_hz: float = Field(gt=0)
    high_hz: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> FrequencyBand:
        if self.high_hz < self.low_hz:
            raise ValueError("high_hz < low_hz")
        return self

    @property
    def centre_hz(self) -> float:
        return 0.5 * (self.low_hz + self.high_hz)


class TleSource(_Strict):
    provider: str = "celestrak"
    group: str | None = None  # CelesTrak GROUP= name
    catnr: list[int] = Field(default_factory=list)  # explicit NORAD ids (alternative)
    name_prefix: str | None = None  # optional filter on the TLE name line


class ConstellationConfig(_Strict):
    name: str
    band: str
    downlink: FrequencyBand
    modulation: str | None = None
    polarization: str | None = None
    observables: list[ObsKind]
    tle: TleSource
    expected_satellites: int | None = None
    sources: list[Source] = Field(min_length=1)
    verified_on: _dt.date
    unverified: list[str] = Field(default_factory=list)
    notes: str = ""


class SiteConfig(_Strict):
    name: str
    lat_deg: float = Field(ge=-90, le=90)
    lon_deg: float = Field(ge=-180, le=360)
    height_m: float  # WGS-84 ellipsoidal height
    min_elevation_deg: float = Field(default=10.0, ge=-5, lt=90)
    note: str = ""
    approximate: bool = False  # True until the antenna position is surveyed
    source: str = ""
    horizontal_sigma_m: float | None = None
    vertical_sigma_m: float | None = None

    def geodetic(self) -> GeodeticPosition:
        return GeodeticPosition.from_degrees(self.lat_deg, self.lon_deg, self.height_m)


def load_yaml(path: str | Path, model: type[M]) -> M:
    data: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return model.model_validate(data)


def load_constellation(name_or_path: str | Path, config_dir: str | Path = "configs") -> ConstellationConfig:
    """Load ``configs/constellations/<name>.yaml`` or an explicit YAML path."""
    p = Path(name_or_path)
    if p.suffix not in (".yaml", ".yml"):
        p = Path(config_dir) / "constellations" / f"{name_or_path}.yaml"
    return load_yaml(p, ConstellationConfig)


def load_site(path: str | Path) -> SiteConfig:
    return load_yaml(path, SiteConfig)
