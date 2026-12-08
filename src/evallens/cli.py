"""Command line: fetch -> run -> report."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from evallens.analysis.helpsteer2 import rater_reliability
from evallens.analysis.mtbench import (
    human_reference,
    judge_vs_human,
    kappa_gap,
    position_inconsistency,
)
from evallens.data.fetch import DataIntegrityError, MissingDataError, fetch
from evallens.data.loaders import load_helpsteer2_ratings, load_mtbench
from evallens.data.registry import DATASETS
from evallens.summary import RunManifest, Summary, read_summary, write_summary

app = typer.Typer(add_completion=False, help="Judge-human agreement on public evaluation data.")

CacheDir = Annotated[Path, typer.Option(help="Where downloaded datasets are kept.")]
SummaryPath = Annotated[Path, typer.Option(help="Summary JSON artefact.")]
SitePath = Annotated[Path, typer.Option(help="Output HTML report.")]

DEFAULT_CACHE = Path("data/cache")
DEFAULT_SUMMARY = Path("artefacts/summary.json")
DEFAULT_SITE = Path("site/index.html")


@app.command("fetch")
def fetch_cmd(cache_dir: CacheDir = DEFAULT_CACHE) -> None:
    """Download the pinned datasets and verify their checksums."""
    for name in DATASETS:
        try:
            path = fetch(name, cache_dir)
        except DataIntegrityError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from None
        typer.echo(f"ok  {name}  {path}")


@app.command("run")
def run_cmd(
    cache_dir: CacheDir = DEFAULT_CACHE,
    out: SummaryPath = DEFAULT_SUMMARY,
    seed: int = 0,
    n_boot: Annotated[int, typer.Option(min=100)] = 2000,
) -> None:
    """Compute every metric and write the summary artefact."""
    try:
        gpt4, human = load_mtbench(cache_dir)
        ratings = load_helpsteer2_ratings(cache_dir)
    except (MissingDataError, DataIntegrityError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
    summary = Summary(
        manifest=RunManifest.current(seed=seed, n_boot=n_boot),
        judge_vs_human=judge_vs_human(gpt4, human, n_boot=n_boot, seed=seed),
        human_reference=human_reference(human, n_boot=n_boot, seed=seed),
        kappa_gap=kappa_gap(gpt4, human, n_boot=n_boot, seed=seed),
        position_inconsistency=position_inconsistency(gpt4),
        rater_reliability=rater_reliability(ratings, n_boot=n_boot, seed=seed),
    )
    write_summary(summary, out)
    typer.echo(f"wrote {out}")


@app.command("report")
def report_cmd(summary: SummaryPath = DEFAULT_SUMMARY, out: SitePath = DEFAULT_SITE) -> None:
    """Render the static HTML report from the summary artefact."""
    from evallens.report.build import build_report

    if not summary.exists():
        typer.echo(f"error: {summary} not found; run `evallens run` first", err=True)
        raise typer.Exit(2)
    build_report(read_summary(summary), out)
    typer.echo(f"wrote {out}")


@app.command("readme")
def readme_cmd(summary: SummaryPath = DEFAULT_SUMMARY, readme: Path = Path("README.md")) -> None:
    """Rewrite the README results table from the summary artefact."""
    from evallens.report.readme import update_readme

    if not summary.exists():
        typer.echo(f"error: {summary} not found; run `evallens run` first", err=True)
        raise typer.Exit(2)
    try:
        update_readme(readme, read_summary(summary))
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"updated {readme}")


@app.command("demo")
def demo_cmd(cache_dir: CacheDir = DEFAULT_CACHE) -> None:
    """fetch, run and report in one go."""
    fetch_cmd(cache_dir)
    run_cmd(cache_dir, DEFAULT_SUMMARY, seed=0, n_boot=2000)
    report_cmd(DEFAULT_SUMMARY, DEFAULT_SITE)
