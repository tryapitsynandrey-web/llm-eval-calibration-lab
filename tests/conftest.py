"""Small cached files for data tests."""

import gzip
import json
from pathlib import Path

import polars as pl
import pytest

from evallens.data.fetch import cached_path


@pytest.fixture
def fixture_cache(tmp_path: Path) -> Path:
    for name in ("mtbench_gpt4", "mtbench_human"):
        path = cached_path(name, tmp_path)
        path.parent.mkdir(parents=True)
        pl.DataFrame(
            {
                "question_id": [1],
                "model_a": ["a"],
                "model_b": ["b"],
                "turn": [1],
                "judge": ["judge"],
                "winner": ["model_a"],
                "conversation_a": ["hello"],
                "conversation_b": ["world"],
            }
        ).write_parquet(path)

    path = cached_path("helpsteer2_disagreements", tmp_path)
    path.parent.mkdir(parents=True)
    items = [
        {
            "prompt": "first",
            "response": "answer one",
            "helpfulness": [1, 2, 3],
            "correctness": [1, 2, 3],
            "coherence": [1, 2, 3],
            "complexity": [1, 2, 3],
            "verbosity": [1, 2, 3],
        },
        {
            "prompt": "second",
            "response": "answer two",
            "helpfulness": [4],
            "correctness": [1, None, 3],
            "coherence": [2],
            "complexity": [2],
            "verbosity": [2],
        },
        {
            "prompt": "third",
            "response": "answer three",
            "helpfulness": [1, 2],
            "correctness": [2],
            "coherence": [3],
            "complexity": [4],
        },
    ]
    with gzip.open(path, "wt", encoding="utf-8") as target:
        for item in items:
            target.write(json.dumps(item) + "\n")
    return tmp_path


REAL_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


@pytest.fixture(scope="session")
def mtbench() -> tuple[pl.DataFrame, pl.DataFrame]:
    """The real MT-Bench files; `data` tests need `evallens fetch` first."""
    from evallens.data.fetch import MissingDataError
    from evallens.data.loaders import load_mtbench

    try:
        return load_mtbench(REAL_CACHE)
    except MissingDataError as exc:
        pytest.skip(str(exc))
