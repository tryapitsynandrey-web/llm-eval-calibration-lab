"""HelpSteer2: how consistently human annotators rate the same response.

Ratings are on a 0-4 scale and treated as interval data. A response with a
single rating for an attribute cannot be paired and is left out.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from evallens.analysis.results import AttributeAlpha, Estimate
from evallens.metrics.agreement import alpha_from_counts, value_counts
from evallens.metrics.bootstrap import bootstrap_ci


def rater_reliability(
    ratings: pl.DataFrame, *, n_boot: int = 2000, seed: int = 0
) -> list[AttributeAlpha]:
    results: list[AttributeAlpha] = []
    for attribute in sorted(ratings["attribute"].unique().to_list()):
        sub = ratings.filter(pl.col("attribute") == attribute)
        n_raters = int(sub["rater_idx"].max()) + 1  # pyright: ignore[reportArgumentType]
        items = sub["item_id"].unique().sort()
        item_pos = sub.join(
            pl.DataFrame({"item_id": items, "_pos": np.arange(items.len())}), on="item_id"
        )
        matrix = np.full((n_raters, items.len()), np.nan)
        matrix[item_pos["rater_idx"].to_numpy(), item_pos["_pos"].to_numpy()] = item_pos[
            "rating"
        ].to_numpy()

        counts, values = value_counts(matrix)
        counts = counts[counts.sum(axis=1) >= 2]
        n_items = counts.shape[0]
        alpha = alpha_from_counts(counts, values, "interval")
        ci = bootstrap_ci(
            lambda i, c=counts, v=values: alpha_from_counts(c[i], v, "interval"),
            max(n_items, 1),
            n_boot=n_boot,
            seed=seed,
        )
        estimate = Estimate.of(alpha, ci, n_items)
        results.append(AttributeAlpha(attribute=attribute, n_items=n_items, alpha=estimate))
    return results
