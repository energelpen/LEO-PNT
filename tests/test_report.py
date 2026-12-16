"""Weekly figure report: embedding is idempotent and figures come from saved runs."""

from __future__ import annotations

from pathlib import Path

from leo_pnt.analysis.report import Figure, build_week, embed

ROOT = Path(__file__).resolve().parents[1]


def test_embed_replaces_block(tmp_path: Path) -> None:
    md = tmp_path / "WEEK_09.md"
    md.write_text("# Week 9\n\ntext\n", encoding="utf-8")
    embed(md, [Figure("a.png", "first")], [], 9)
    embed(md, [Figure("b.png", "second")], ["missing x"], 9)
    t = md.read_text(encoding="utf-8")
    assert t.count("<!-- figures:begin -->") == 1
    assert "figures/WEEK_09/b.png" in t and "a.png" not in t and "missing x" in t
    assert t.startswith("# Week 9\n\ntext")


def test_week1_figures_build(tmp_path: Path) -> None:
    root = tmp_path
    (root / "docs" / "weekly").mkdir(parents=True)
    (root / "tests" / "fixtures").mkdir(parents=True)
    (root / "configs").mkdir()
    for rel in ("tests/fixtures/orbcomm_2026-12-16.tle", "configs/site.yaml"):
        (root / rel).write_bytes((ROOT / rel).read_bytes())
    figs, notes = build_week(1, root)
    assert {f.file for f in figs} >= {"w1_skyplot.png", "w1_elevation_doppler.png", "w1_ground_tracks.png"}
    assert any("week01_validation" in n for n in notes)  # no results dir here: skipped, not invented
    assert (root / "docs" / "weekly" / "figures" / "WEEK_01" / "w1_skyplot.png").stat().st_size > 10_000
