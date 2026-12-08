"""MT-Bench: the published GPT-4 pairwise judge against human experts.

LMSYS judged each pair in both answer orders and recorded "tie (inconsistent)"
when the two orders disagreed. For agreement that label counts as a tie (as in
the MT-Bench paper); it is also reported on its own as position consistency.

The two files store the same pair of models in either order, so every row is
first put in one canonical order with the winner flipped to match.

Verdicts on one question share the prompt, so the bootstrap resamples the 80
questions (clusters), not individual verdicts. Every kappa is computed from
one pooled table of all verdict pairs in the resample.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from evallens.analysis.results import Estimate, HumanRef, JudgeHuman, KappaGap, Rate
from evallens.metrics.agreement import kappa_from_table
from evallens.metrics.bootstrap import bootstrap_ci
from evallens.metrics.rates import wilson_interval

LABELS = ("model_a", "model_b", "tie")
KEYS = ["question_id", "model_a", "model_b", "turn"]
INCONSISTENT = "tie (inconsistent)"

_Tables = NDArray[np.float64]


def canonical(df: pl.DataFrame) -> pl.DataFrame:
    """Order each pair alphabetically by model name; flip the winner when swapped."""
    swap = pl.col("model_a") > pl.col("model_b")
    flipped = pl.col("winner").replace({"model_a": "model_b", "model_b": "model_a"})
    return df.with_columns(
        pl.when(swap).then(pl.col("model_b")).otherwise(pl.col("model_a")).alias("model_a"),
        pl.when(swap).then(pl.col("model_a")).otherwise(pl.col("model_b")).alias("model_b"),
        pl.when(swap).then(flipped).otherwise(pl.col("winner")).alias("winner"),
    )


def _label_index(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .replace_strict({label: i for i, label in enumerate(LABELS)}, return_dtype=pl.Int64)
        .alias(f"{col}_idx")
    )


def _tables(
    pairs: pl.DataFrame, x: str, y: str, questions: NDArray[np.int64], w: float = 1.0
) -> _Tables:
    """One 3x3 table per question; ``questions`` fixes the cluster order."""
    cluster = np.searchsorted(questions, pairs["question_id"].to_numpy())
    tables = np.zeros((questions.size, 3, 3))
    np.add.at(tables, (cluster, pairs[x].to_numpy(), pairs[y].to_numpy()), w)
    return tables


def _agreement(tables: _Tables) -> float:
    total = tables.sum()
    return float(np.trace(tables.sum(axis=0)) / total) if total else float("nan")


def _kappa(tables: _Tables) -> float:
    pooled = tables.sum(axis=0)
    return kappa_from_table(pooled) if pooled.sum() else float("nan")


def _estimates(tables: _Tables, n: int, n_boot: int, seed: int) -> tuple[Estimate, Estimate]:
    k = tables.shape[0]
    raw_ci = bootstrap_ci(lambda i: _agreement(tables[i]), k, n_boot=n_boot, seed=seed)
    kappa_ci = bootstrap_ci(lambda i: _kappa(tables[i]), k, n_boot=n_boot, seed=seed)
    return Estimate.of(_agreement(tables), raw_ci, n), Estimate.of(_kappa(tables), kappa_ci, n)


def _questions(df: pl.DataFrame) -> NDArray[np.int64]:
    return np.unique(df["question_id"].to_numpy()).astype(np.int64)


def _judge_pairs(gpt4: pl.DataFrame, human: pl.DataFrame) -> pl.DataFrame:
    judge = canonical(gpt4).select(
        *KEYS, pl.col("winner").replace(INCONSISTENT, "tie").alias("judge_winner")
    )
    return (
        canonical(human)
        .join(judge, on=KEYS, how="inner")
        .with_columns(_label_index("judge_winner"), _label_index("winner"))
    )


def _expert_pairs(human: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Unordered pairs of different experts on the same item.

    Identical repeats by one expert count once. An expert who gave one item
    different verdicts is left out for that item, so the result does not depend
    on row order; the number of such cases is returned so it can be reported.
    """
    ch = canonical(human).unique(subset=[*KEYS, "judge", "winner"])
    conflicting = ch.group_by([*KEYS, "judge"]).agg(pl.len().alias("k")).filter(pl.col("k") > 1)
    first = ch.join(conflicting, on=[*KEYS, "judge"], how="anti")
    left = first.select(*KEYS, pl.col("judge").alias("j1"), pl.col("winner").alias("w1"))
    right = first.select(*KEYS, pl.col("judge").alias("j2"), pl.col("winner").alias("w2"))
    pairs = (
        left.join(right, on=KEYS, how="inner")
        .filter(pl.col("j1") < pl.col("j2"))
        .with_columns(_label_index("w1"), _label_index("w2"))
    )
    return pairs, conflicting.height


def _symmetric(pairs: pl.DataFrame, questions: NDArray[np.int64]) -> _Tables:
    # experts are exchangeable: each unordered pair adds half a count to both cells
    return _tables(pairs, "w1_idx", "w2_idx", questions, 0.5) + _tables(
        pairs, "w2_idx", "w1_idx", questions, 0.5
    )


def judge_vs_human(
    gpt4: pl.DataFrame, human: pl.DataFrame, *, n_boot: int = 2000, seed: int = 0
) -> JudgeHuman:
    pairs = _judge_pairs(gpt4, human)
    if pairs.is_empty():
        raise ValueError("no MT-Bench items have both a judge and a human verdict")
    questions = _questions(pairs)
    tables = _tables(pairs, "judge_winner_idx", "winner_idx", questions)
    raw, kappa = _estimates(tables, pairs.height, n_boot, seed)

    decisive = pairs.filter((pl.col("judge_winner") != "tie") & (pl.col("winner") != "tie"))
    if decisive.is_empty():
        no_ties = Estimate(value=None, lo=None, hi=None, n=0)
    else:
        no_tie_tables = _tables(decisive, "judge_winner_idx", "winner_idx", _questions(decisive))
        no_ties, _ = _estimates(no_tie_tables, decisive.height, n_boot, seed)

    return JudgeHuman(
        n=pairs.height,
        n_questions=int(questions.size),
        raw_agreement=raw,
        kappa=kappa,
        raw_agreement_no_ties=no_ties,
        confusion=tables.sum(axis=0).astype(int).tolist(),
    )


def human_reference(human: pl.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> HumanRef:
    pairs, conflicting = _expert_pairs(human)
    empty = Estimate(value=None, lo=None, hi=None, n=0)
    if pairs.is_empty():
        return HumanRef(
            n_pairs=0,
            n_items=0,
            n_questions=0,
            n_conflicting_repeats=conflicting,
            raw_agreement=empty,
            kappa=empty,
        )
    questions = _questions(pairs)
    raw, kappa = _estimates(_symmetric(pairs, questions), pairs.height, n_boot, seed)
    return HumanRef(
        n_pairs=pairs.height,
        n_items=pairs.select(KEYS).unique().height,
        n_questions=int(questions.size),
        n_conflicting_repeats=conflicting,
        raw_agreement=raw,
        kappa=kappa,
    )


def kappa_gap(
    gpt4: pl.DataFrame, human: pl.DataFrame, *, n_boot: int = 2000, seed: int = 0
) -> KappaGap:
    """Judge-expert kappa minus expert-expert kappa on the same items.

    Only items rated by two or more different experts enter both sides, and
    one bootstrap resamples questions for both, so the interval is for the
    difference itself. An interval that contains 0 means no detectable
    difference, which is not the same as showing the two are equivalent.
    """
    expert_pairs, _ = _expert_pairs(human)
    judge_pairs = _judge_pairs(gpt4, human)
    shared = expert_pairs.select(KEYS).unique().join(judge_pairs.select(KEYS).unique(), on=KEYS)
    expert_pairs = expert_pairs.join(shared, on=KEYS, how="semi")
    judge_pairs = judge_pairs.join(shared, on=KEYS, how="semi")
    if expert_pairs.is_empty() or judge_pairs.is_empty():
        empty = Estimate(value=None, lo=None, hi=None, n=0)
        return KappaGap(n_items=0, judge_kappa=empty, expert_kappa=empty, difference=empty)

    questions = _questions(expert_pairs)
    judge_t = _tables(judge_pairs, "judge_winner_idx", "winner_idx", questions)
    expert_t = _symmetric(expert_pairs, questions)
    k = questions.size

    def diff(i: NDArray[np.intp]) -> float:
        return _kappa(judge_t[i]) - _kappa(expert_t[i])

    _, judge_kappa = _estimates(judge_t, judge_pairs.height, n_boot, seed)
    _, expert_kappa = _estimates(expert_t, expert_pairs.height, n_boot, seed)
    difference = Estimate.of(
        diff(np.arange(k)), bootstrap_ci(diff, k, n_boot=n_boot, seed=seed), shared.height
    )
    return KappaGap(
        n_items=shared.height,
        judge_kappa=judge_kappa,
        expert_kappa=expert_kappa,
        difference=difference,
    )


def position_inconsistency(gpt4: pl.DataFrame) -> Rate:
    n = gpt4.height
    k = int((gpt4["winner"] == INCONSISTENT).sum())
    lo, hi = wilson_interval(k, n)
    return Rate(k=k, n=n, rate=k / n, lo=lo, hi=hi)
