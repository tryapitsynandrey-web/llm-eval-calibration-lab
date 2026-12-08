import re

import pytest

from evallens.analysis.results import Estimate
from evallens.report.build import ink_on, num, pct, render, viridis
from evallens.summary import Summary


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


@pytest.mark.parametrize(
    ("judge", "ref", "expected"),
    [
        ((0.30, 0.35), (0.40, 0.50), "behind"),
        ((0.40, 0.48), (0.45, 0.50), "level"),
        ((0.60, 0.70), (0.40, 0.50), "ahead"),
        ((None, None), (0.40, 0.50), "unknown"),
    ],
)
def test_standing_uses_interval_overlap(
    judge: tuple[float | None, float | None], ref: tuple[float, float], expected: str
) -> None:
    from evallens.report.build import standing

    j = Estimate(value=None, lo=judge[0], hi=judge[1], n=1)
    r = Estimate(value=None, lo=ref[0], hi=ref[1], n=1)
    assert standing(j, r) == expected


def test_tie_disagreement_share() -> None:
    from evallens.report.build import tie_disagreement_share

    # off-diagonal: a/b = 1, b/a = 1, a/tie = 2 -> 2 of 4 involve a tie
    assert tie_disagreement_share([[5, 1, 2], [1, 5, 0], [0, 0, 5]]) == 0.5
    assert tie_disagreement_share([[3, 0, 0], [0, 3, 0], [0, 0, 3]]) is None
