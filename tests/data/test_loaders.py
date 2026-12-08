"""Cached data shape and null handling."""

from pathlib import Path

import polars as pl

from evallens.data.loaders import (
    HELPSTEER2_ATTRIBUTES,
    MTBENCH_COLUMNS,
    load_helpsteer2_ratings,
    load_mtbench,
)


def test_load_mtbench_selects_columns(fixture_cache: Path) -> None:
    gpt4, human = load_mtbench(fixture_cache)
    for frame in (gpt4, human):
        assert frame.columns == list(MTBENCH_COLUMNS)
        assert frame.dtypes == [pl.Int64, pl.String, pl.String, pl.Int64, pl.String, pl.String]
        assert frame.height == 1


def test_load_helpsteer2_ratings(fixture_cache: Path) -> None:
    ratings = load_helpsteer2_ratings(fixture_cache)
    assert ratings.columns == ["item_id", "attribute", "rater_idx", "rating"]
    assert ratings.dtypes == [pl.UInt32, pl.Utf8, pl.UInt8, pl.Int8]
    assert ratings.height == 26
    assert set(ratings["attribute"].to_list()) == set(HELPSTEER2_ATTRIBUTES)

    helpfulness = ratings.filter((pl.col("item_id") == 1) & (pl.col("attribute") == "helpfulness"))
    assert helpfulness.height == 1
    assert helpfulness["rater_idx"].to_list() == [0]

    correctness = ratings.filter((pl.col("item_id") == 1) & (pl.col("attribute") == "correctness"))
    assert correctness["rater_idx"].to_list() == [0, 2]

    verbosity = ratings.filter((pl.col("item_id") == 2) & (pl.col("attribute") == "verbosity"))
    assert verbosity.is_empty()
