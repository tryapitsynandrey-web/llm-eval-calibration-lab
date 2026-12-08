"""MT-Bench: the published GPT-4 pairwise judge against human experts.

LMSYS judged each pair in both answer orders and labelled the verdict
"tie (inconsistent)" when the two orders disagreed.

The files store the same pair of models in either order (the judge file says
gpt-4 vs claude-v1 where an expert row may say claude-v1 vs gpt-4), so every
row is first put in one canonical order with the winner flipped to match. That label is counted as a
tie for agreement (as in the MT-Bench paper) and also reported on its own as a
position-consistency measure.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from evallens.analysis.results import Estimate, HumanRef, JudgeHuman, Rate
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


def _item_tables(pairs: pl.DataFrame, x: str, y: str, weight: float = 1.0) -> _Tables:
    """One 3x3 table per item, so the bootstrap resamples items, not rows."""
    item = pairs.select(pl.struct(KEYS).rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()
    tables = np.zeros((int(item.max()) + 1, 3, 3))
    np.add.at(tables, (item, pairs[x].to_numpy(), pairs[y].to_numpy()), weight)
    return tables


def _agreement(tables: _Tables) -> float:
    total = tables.sum()
    return float(np.trace(tables.sum(axis=0)) / total) if total else float("nan")


def _estimates(tables: _Tables, n: int, n_boot: int, seed: int) -> tuple[Estimate, Estimate]:
    pooled = tables.sum(axis=0)
    n_items = tables.shape[0]
    raw_ci = bootstrap_ci(lambda i: _agreement(tables[i]), n_items, n_boot=n_boot, seed=seed)
    kappa_ci = bootstrap_ci(
        lambda i: kappa_from_table(tables[i].sum(axis=0)), n_items, n_boot=n_boot, seed=seed
    )
    return (
        Estimate.of(_agreement(tables), raw_ci, n),
        Estimate.of(kappa_from_table(pooled), kappa_ci, n),
    )


def judge_vs_human(
    gpt4: pl.DataFrame, human: pl.DataFrame, *, n_boot: int = 2000, seed: int = 0
) -> JudgeHuman:
    gpt4, human = canonical(gpt4), canonical(human)
    judge = gpt4.select(*KEYS, pl.col("winner").replace(INCONSISTENT, "tie").alias("judge_winner"))
    pairs = human.join(judge, on=KEYS, how="inner").with_columns(
        _label_index("judge_winner"), _label_index("winner")
    )
    if pairs.is_empty():
        raise ValueError("no MT-Bench items have both a judge and a human verdict")
    tables = _item_tables(pairs, "judge_winner_idx", "winner_idx")
    raw, kappa = _estimates(tables, pairs.height, n_boot, seed)

    decisive = pairs.filter((pl.col("judge_winner") != "tie") & (pl.col("winner") != "tie"))
    if decisive.is_empty():
        no_ties = Estimate(value=None, lo=None, hi=None, n=0)
    else:
        no_tie_tables = _item_tables(decisive, "judge_winner_idx", "winner_idx")
        no_ties, _ = _estimates(no_tie_tables, decisive.height, n_boot, seed)

    return JudgeHuman(
        n=pairs.height,
        n_items=tables.shape[0],
        raw_agreement=raw,
        kappa=kappa,
        raw_agreement_no_ties=no_ties,
        confusion=tables.sum(axis=0).astype(int).tolist(),
    )


def human_reference(human: pl.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> HumanRef:
    """Agreement between two different experts on the same item.

    Experts are exchangeable, so each unordered pair adds half a count to both
    cells; the table is symmetric. An expert who judged an item twice keeps
    the first verdict only.
    """
    first = canonical(human).unique(subset=[*KEYS, "judge"], keep="first", maintain_order=True)
    left = first.select(*KEYS, pl.col("judge").alias("j1"), pl.col("winner").alias("w1"))
    right = first.select(*KEYS, pl.col("judge").alias("j2"), pl.col("winner").alias("w2"))
    pairs = (
        left.join(right, on=KEYS, how="inner")
        .filter(pl.col("j1") < pl.col("j2"))
        .with_columns(_label_index("w1"), _label_index("w2"))
    )
    empty = Estimate(value=None, lo=None, hi=None, n=0)
    if pairs.is_empty():
        return HumanRef(n_pairs=0, n_items=0, raw_agreement=empty, kappa=empty)
    tables = _item_tables(pairs, "w1_idx", "w2_idx", 0.5) + _item_tables(
        pairs, "w2_idx", "w1_idx", 0.5
    )
    raw, kappa = _estimates(tables, pairs.height, n_boot, seed)
    return HumanRef(n_pairs=pairs.height, n_items=tables.shape[0], raw_agreement=raw, kappa=kappa)


def position_inconsistency(gpt4: pl.DataFrame) -> Rate:
    n = gpt4.height
    k = int((gpt4["winner"] == INCONSISTENT).sum())
    lo, hi = wilson_interval(k, n)
    return Rate(k=k, n=n, rate=k / n, lo=lo, hi=hi)
