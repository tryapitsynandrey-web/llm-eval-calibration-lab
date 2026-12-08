"""The run artefact: every number in the report and README comes from here."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evallens import __version__
from evallens.analysis.results import AttributeAlpha, HumanRef, JudgeHuman, KappaGap, Rate
from evallens.data.registry import DATASETS


class DatasetPin(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    repo: str
    revision: str
    path: str
    sha256: str


class RunManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    evallens_version: str
    created_utc: str
    git_commit: str | None
    seed: int
    n_boot: int
    datasets: list[DatasetPin]

    @classmethod
    def current(cls, *, seed: int, n_boot: int) -> RunManifest:
        return cls(
            evallens_version=__version__,
            created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit=_git_commit(),
            seed=seed,
            n_boot=n_boot,
            datasets=[
                DatasetPin(name=k, repo=v.repo, revision=v.revision, path=v.path, sha256=v.sha256)
                for k, v in DATASETS.items()
            ],
        )


class Summary(BaseModel):
    model_config = ConfigDict(frozen=True)

    manifest: RunManifest
    judge_vs_human: JudgeHuman
    human_reference: HumanRef
    kappa_gap: KappaGap
    position_inconsistency: Rate
    rater_reliability: list[AttributeAlpha]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def write_summary(summary: Summary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read_summary(path: Path) -> Summary:
    return Summary.model_validate_json(path.read_text(encoding="utf-8"))
