import polars as pl
import pytest

from evallens.analysis.mtbench import (
    LABELS,
    human_reference,
    judge_vs_human,
    kappa_gap,
    position_inconsistency,
)

KEYS = {"question_id": 1, "model_a": "m1", "model_b": "m2", "turn": 1}


def frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame([{**KEYS, **r} for r in rows])


def test_labels_are_the_three_verdicts() -> None:
    assert LABELS == ("model_a", "model_b", "tie")


def test_inconsistent_tie_counts_as_tie_and_confusion_is_judge_by_human() -> None:
    gpt4 = pl.DataFrame(
        [
            {**KEYS, "question_id": 1, "judge": "gpt4_pair", "winner": "tie (inconsistent)"},
            {**KEYS, "question_id": 2, "judge": "gpt4_pair", "winner": "model_a"},
        ]
    )
    human = pl.DataFrame(
        [
            {**KEYS, "question_id": 1, "judge": "expert_1", "winner": "tie"},
            {**KEYS, "question_id": 2, "judge": "expert_1", "winner": "model_b"},
            {**KEYS, "question_id": 3, "judge": "expert_1", "winner": "model_b"},
        ]
    )
    r = judge_vs_human(gpt4, human, n_boot=50)
    assert r.n == 2  # question 3 has no judge verdict
    assert r.raw_agreement.value == pytest.approx(0.5)
    # rows: judge verdict, columns: human verdict, order LABELS
    assert r.confusion == [[0, 1, 0], [0, 0, 0], [0, 0, 1]]
    assert r.raw_agreement_no_ties.n == 1
    assert r.raw_agreement_no_ties.value == pytest.approx(0.0)


def test_human_reference_uses_only_distinct_experts() -> None:
    human = frame(
        [
            {"judge": "expert_1", "winner": "model_a"},
            {"judge": "expert_1", "winner": "model_a"},  # identical repeat counts once
            {"judge": "expert_2", "winner": "model_a"},
            {"judge": "expert_3", "winner": "model_a"},
            {"judge": "expert_3", "winner": "model_b"},  # self-conflict: expert_3 left out
        ]
    )
    r = human_reference(human, n_boot=50)
    assert r.n_items == 1
    assert r.n_pairs == 1
    assert r.raw_agreement.value == pytest.approx(1.0)
    assert r.n_conflicting_repeats == 1


def test_human_reference_skips_items_with_one_expert() -> None:
    human = frame([{"judge": "expert_1", "winner": "model_a"}])
    assert human_reference(human, n_boot=10).n_pairs == 0


def test_position_inconsistency_rate_and_wilson_interval() -> None:
    gpt4 = frame(
        [{"judge": "gpt4_pair", "winner": "tie (inconsistent)"}]
        + [{"judge": "gpt4_pair", "winner": "model_a"}] * 3
    )
    r = position_inconsistency(gpt4)
    assert (r.k, r.n) == (1, 4)
    assert r.rate == pytest.approx(0.25)
    assert 0.0 < r.lo < 0.25 < r.hi < 1.0


@pytest.mark.data
def test_reproduces_published_mt_bench_agreement(
    mtbench: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    """Zheng et al. (2023) report 66% (with ties) and 85% (without) for GPT-4 vs experts."""
    gpt4, human = mtbench
    r = judge_vs_human(gpt4, human, n_boot=200)
    assert r.n == human.height == 3355  # every expert verdict finds its judge verdict
    assert r.raw_agreement.value == pytest.approx(0.66, abs=0.005)
    assert r.raw_agreement_no_ties.n == 2129
    assert r.raw_agreement_no_ties.value == pytest.approx(0.856, abs=0.005)
    p = position_inconsistency(gpt4)
    assert (p.k, p.n) == (380, 2400)


def test_pairs_stored_in_opposite_order_are_matched_with_flipped_winner() -> None:
    gpt4 = pl.DataFrame(
        [
            {
                "question_id": 1,
                "model_a": "zeta",
                "model_b": "alpha",
                "turn": 1,
                "judge": "gpt4_pair",
                "winner": "model_a",
            }
        ]
    )
    human = pl.DataFrame(
        [
            # same pair, stored the other way round: "model_b" here is zeta
            {
                "question_id": 1,
                "model_a": "alpha",
                "model_b": "zeta",
                "turn": 1,
                "judge": "expert_1",
                "winner": "model_b",
            },
            {
                "question_id": 1,
                "model_a": "zeta",
                "model_b": "alpha",
                "turn": 1,
                "judge": "expert_2",
                "winner": "model_a",
            },
        ]
    )
    jh = judge_vs_human(gpt4, human, n_boot=20)
    assert jh.n == 2
    assert jh.raw_agreement.value == pytest.approx(1.0)
    ref = human_reference(human, n_boot=20)
    assert ref.n_pairs == 1
    assert ref.raw_agreement.value == pytest.approx(1.0)


def _pairs(question_id: int, judge: str, experts: list[str]) -> list[dict[str, object]]:
    keys = {**KEYS, "question_id": question_id}
    rows: list[dict[str, object]] = [{**keys, "judge": "gpt4_pair", "winner": judge}]
    rows += [{**keys, "judge": f"expert_{i}", "winner": w} for i, w in enumerate(experts)]
    return rows


def test_kappa_gap_uses_only_items_with_two_experts() -> None:
    rows = (
        _pairs(1, "model_a", ["model_a", "model_a"])
        + _pairs(2, "model_b", ["model_b", "model_a"])
        + _pairs(3, "tie", ["tie", "tie"])
        + _pairs(4, "model_a", ["model_b"])  # one expert: excluded from both sides
    )
    # two experts but no judge verdict: excluded from the expert side too
    rows += [{**KEYS, "question_id": 5, "judge": f"expert_{i}", "winner": "tie"} for i in (0, 1)]
    df = pl.DataFrame(rows)
    gpt4, human = (
        df.filter(pl.col("judge") == "gpt4_pair"),
        df.filter(pl.col("judge") != "gpt4_pair"),
    )
    gap = kappa_gap(gpt4, human, n_boot=50)
    assert gap.n_items == 3
    assert gap.judge_kappa.n == 6  # 2 + 2 + 2 judge-expert pairs on the shared items
    assert gap.expert_kappa.n == 3
    assert gap.difference.value == pytest.approx(
        gap.judge_kappa.value - gap.expert_kappa.value  # type: ignore[operator]
    )


def test_bootstrap_resamples_questions_not_verdicts() -> None:
    # 10 verdicts on one question: one cluster, so every draw is the same table
    gpt4 = frame([{"judge": "gpt4_pair", "winner": "model_a"}])
    human = frame([{"judge": f"expert_{i}", "winner": "model_a"} for i in range(10)])
    r = judge_vs_human(gpt4, human, n_boot=50)
    assert r.n_questions == 1
    assert r.raw_agreement.lo == r.raw_agreement.hi == pytest.approx(1.0)
