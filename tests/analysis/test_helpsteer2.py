import polars as pl
import pytest

from evallens.analysis.helpsteer2 import rater_reliability


def long(rows: list[tuple[int, str, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema=["item_id", "attribute", "rater_idx", "rating"], orient="row"
    ).with_columns(pl.col("rating").cast(pl.Int8))


def test_perfect_raters_give_alpha_one_and_single_ratings_are_ignored() -> None:
    rows = [(i, "helpfulness", r, i % 5) for i in range(10) for r in range(3)]
    rows.append((99, "helpfulness", 0, 4))  # one rating only: unpairable
    [res] = rater_reliability(long(rows), n_boot=50)
    assert res.attribute == "helpfulness"
    assert res.n_items == 10
    assert res.alpha.value == pytest.approx(1.0)


def test_missing_attribute_is_not_treated_as_zero() -> None:
    rows = [(i, "verbosity", r, i % 5) for i in range(10) for r in range(2)]
    rows += [(i, "coherence", r, 2 + (i + r) % 2) for i in range(10) for r in range(2)]
    out = {a.attribute: a for a in rater_reliability(long(rows), n_boot=50)}
    assert set(out) == {"coherence", "verbosity"}
    assert out["verbosity"].n_items == 10
