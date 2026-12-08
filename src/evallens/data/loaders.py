"""Load compact evaluation tables from cached files."""

import gzip
import json
from pathlib import Path

import polars as pl

from evallens.data.fetch import require

MTBENCH_COLUMNS = ("question_id", "model_a", "model_b", "turn", "judge", "winner")
HELPSTEER2_ATTRIBUTES = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")


def load_mtbench(cache_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    gpt4 = pl.read_parquet(require("mtbench_gpt4", cache_dir)).select(MTBENCH_COLUMNS)
    human = pl.read_parquet(require("mtbench_human", cache_dir)).select(MTBENCH_COLUMNS)
    return gpt4, human


def load_helpsteer2_ratings(cache_dir: Path) -> pl.DataFrame:
    rows: list[tuple[int, str, int, int]] = []
    path = require("helpsteer2_disagreements", cache_dir)
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for item_id, line in enumerate(source):
            item: dict[str, object] = json.loads(line)
            for attribute in HELPSTEER2_ATTRIBUTES:
                values = item.get(attribute)
                if not isinstance(values, list):
                    continue
                ratings: list[object] = values  # pyright: ignore[reportUnknownVariableType]
                for rater_idx, rating in enumerate(ratings):
                    if isinstance(rating, int) and not isinstance(rating, bool):
                        rows.append((item_id, attribute, rater_idx, rating))
    return pl.DataFrame(
        rows,
        schema={
            "item_id": pl.UInt32,
            "attribute": pl.Utf8,
            "rater_idx": pl.UInt8,
            "rating": pl.Int8,
        },
        orient="row",
    )
