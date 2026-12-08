from pathlib import Path

import pytest

from evallens.report.build import num
from evallens.report.readme import END, START, update_readme
from evallens.summary import Summary


def test_update_replaces_only_the_marked_block(summary: Summary, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\noutro\n", encoding="utf-8")
    update_readme(readme, summary)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro\n") and text.endswith("\noutro\n")
    assert "old" not in text
    assert num(summary.judge_vs_human.kappa.value) in text


def test_missing_markers_raise(summary: Summary, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("no markers\n", encoding="utf-8")
    with pytest.raises(ValueError):
        update_readme(readme, summary)
