import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evallens.analysis.results import Estimate
from evallens.cli import app
from evallens.report.build import ink_on, num, pct, render, viridis
from evallens.summary import Summary, read_summary


@pytest.fixture
def summary(fixture_cache: Path, tmp_path: Path) -> Summary:
    out = tmp_path / "summary.json"
    args = ["run", "--cache-dir", str(fixture_cache), "--out", str(out), "--n-boot", "100"]
    assert CliRunner().invoke(app, args).exit_code == 0
    return read_summary(out)


def test_kpi_values_from_the_summary_appear_in_the_page(summary: Summary) -> None:
    html = render(summary)
    jh, ref = summary.judge_vs_human, summary.human_reference
    for text in (
        num(jh.kappa.value),
        num(ref.kappa.value),
        pct(jh.raw_agreement.value),
        pct(summary.position_inconsistency.rate),
    ):
        assert text in html


def test_page_is_accessible_and_never_prints_nan(summary: Summary) -> None:
    undefined = summary.model_copy(
        update={
            "judge_vs_human": summary.judge_vs_human.model_copy(
                update={"kappa": Estimate(value=None, lo=None, hi=None, n=0)}
            )
        }
    )
    html = render(undefined)
    assert '<html lang="en">' in html
    assert "<title>" in html
    assert "nan" not in html.lower().replace("nanoseconds", "")
    assert "n/a" in html
    # every chart is an image with an accessible name and has a table view
    assert len(re.findall(r'role="img"[^>]*aria-labelledby=', html)) == 2
    assert html.count("Show as table") == 2


def test_colour_helpers() -> None:
    assert viridis(0.0) == "#440154"
    assert viridis(1.0) == "#fde725"
    assert ink_on("#fde725") == "#111827"
    assert ink_on("#440154") == "#ffffff"
