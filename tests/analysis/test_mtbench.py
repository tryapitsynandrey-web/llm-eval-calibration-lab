import polars as pl
import pytest

from evallens.analysis.mtbench import (
    LABELS,
    human_reference,
    judge_vs_human,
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
            {"judge": "expert_1", "winner": "model_b"},  # same expert again: not a pair
            {"judge": "expert_2", "winner": "model_a"},
        ]
    )
    r = human_reference(human, n_boot=50)
    assert r.n_items == 1
    assert r.n_pairs == 1
    assert r.raw_agreement.value == pytest.approx(1.0)  # first verdict per expert is kept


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
