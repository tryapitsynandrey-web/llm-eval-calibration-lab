from pathlib import Path

from typer.testing import CliRunner

from evallens.cli import app
from evallens.summary import read_summary

runner = CliRunner()


def test_run_with_empty_cache_exits_2_with_hint(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--cache-dir", str(tmp_path / "none")])
    assert result.exit_code == 2
    assert "evallens fetch" in result.output


def test_run_writes_a_summary_that_round_trips(fixture_cache: Path, tmp_path: Path) -> None:
    out = tmp_path / "summary.json"
    args = ["run", "--cache-dir", str(fixture_cache), "--out", str(out), "--n-boot", "100"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    summary = read_summary(out)
    assert summary.manifest.n_boot == 100
    assert {d.name for d in summary.manifest.datasets} == {
        "mtbench_gpt4",
        "mtbench_human",
        "helpsteer2_disagreements",
    }


def test_report_without_summary_exits_2(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", "--summary", str(tmp_path / "missing.json")])
    assert result.exit_code == 2
    assert "evallens run" in result.output
