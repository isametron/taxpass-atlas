import shutil

from src.paths import FORECASTS, REPORTS
from tools import figures, pipeline, tables


def test_forecast_check_flags_only_changed_files(tmp_path):
    for name in pipeline.LOCKED:
        shutil.copy(FORECASTS / name, tmp_path / name)
    assert pipeline.compare_forecast(tmp_path) == []
    agg = tmp_path / "japan_2027_aggregates.csv"
    agg.write_bytes(agg.read_bytes() + b"\n")
    assert pipeline.compare_forecast(tmp_path) == ["japan_2027_aggregates.csv"]


def test_pipeline_never_writes_into_forecasts():
    steps = " ".join(" ".join(args) for _, args in pipeline.STEPS)
    assert "--lock" not in steps and "src.forecast.japan_2027" not in steps


def test_output_hashes_cover_report_folders(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "a.png").write_bytes(b"x")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "b.txt").write_bytes(b"y")
    assert list(pipeline.output_hashes(tmp_path)) == ["figures/a.png"]


def test_tables_build_from_committed_reports(tmp_path):
    paths = tables.build(out=tmp_path)
    assert {p.name for p in paths} >= {"estimates.md", "backtests.md", "forecast_2027.md"}
    text = (tmp_path / "estimates.md").read_text(encoding="utf-8")
    assert text.startswith("| Episode |") and "Japan 2019" in text


def test_figures_render(tmp_path):
    out = [figures.categories(e, out=tmp_path) for e in figures.EPISODES]
    out += [figures.backtest_crps(out=tmp_path), figures.replay_pit(out=tmp_path),
            figures.forecast_2027(out=tmp_path), figures.tokyo_update(out=tmp_path)]
    assert all(p.exists() and p.stat().st_size > 10_000 for p in out)
    assert not (tmp_path / "overall_passthrough.png").exists()   # tools.figures leaves src's figure alone
    assert (REPORTS / "figures").exists()
