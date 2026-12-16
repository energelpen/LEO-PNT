"""Saved-run helpers: every result directory records its config, label and git commit."""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml

Label = Literal["SIMULATED", "REAL DATA"]


def git_info(cwd: str | Path = ".") -> dict[str, Any]:
    """Current commit hash and whether the work tree has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def run_dir(name: str, root: str | Path = "results", date: _dt.date | None = None) -> Path:
    d = Path(root) / f"{(date or _dt.datetime.now(_dt.UTC).date()).isoformat()}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_run(directory: Path, label: Label, config: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Write ``config.yaml`` and ``metrics.json`` (with label and git info) into ``directory``."""
    (directory / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    payload = {
        "label": label,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "git": git_info(),
        **metrics,
    }
    (directory / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
