from pathlib import Path

import pytest
from typer.testing import CliRunner

from evallens.cli import app
from evallens.summary import Summary, read_summary


@pytest.fixture
def summary(fixture_cache: Path, tmp_path: Path) -> Summary:
    out = tmp_path / "summary.json"
    args = ["run", "--cache-dir", str(fixture_cache), "--out", str(out), "--n-boot", "100"]
    assert CliRunner().invoke(app, args).exit_code == 0
    return read_summary(out)
