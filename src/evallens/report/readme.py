"""Write the README results table from the summary, so no number is typed by hand."""

from __future__ import annotations

from pathlib import Path

from evallens.analysis.results import Estimate
from evallens.report.build import num, pct
from evallens.summary import Summary

START = "<!-- results:start -->"
END = "<!-- results:end -->"


def _ci(e: Estimate, fmt: str) -> str:
    f = pct if fmt == "pct" else num
    if e.lo is None or e.hi is None:
        return "n/a"
    # an en dash next to a minus sign reads as a range of two negatives
    return f"{f(e.lo)} to {f(e.hi)}" if e.lo < 0 else f"{f(e.lo)}–{f(e.hi)}"


def results_markdown(summary: Summary) -> str:
    jh, ref, pos = summary.judge_vs_human, summary.human_reference, summary.position_inconsistency
    gap = summary.kappa_gap
    rows = [
        (
            "Judge–expert κ, all verdicts (GPT-4 vs MT-Bench experts)",
            num(jh.kappa.value),
            _ci(jh.kappa, "num"),
            f"{jh.n:,} verdicts",
        ),
        (
            "Expert–expert κ, all expert pairs (reference)",
            num(ref.kappa.value),
            _ci(ref.kappa, "num"),
            f"{ref.n_pairs:,} expert pairs",
        ),
        (
            "κ difference, judge − experts, shared items only",
            num(gap.difference.value),
            _ci(gap.difference, "num"),
            f"{gap.n_items:,} items",
        ),
        (
            "Raw agreement, judge–expert",
            pct(jh.raw_agreement.value),
            _ci(jh.raw_agreement, "pct"),
            f"{jh.n:,}",
        ),
        (
            "Raw agreement, expert–expert",
            pct(ref.raw_agreement.value),
            _ci(ref.raw_agreement, "pct"),
            f"{ref.n_pairs:,}",
        ),
        (
            "Raw agreement, judge–expert, ties excluded",
            pct(jh.raw_agreement_no_ties.value),
            _ci(jh.raw_agreement_no_ties, "pct"),
            f"{jh.raw_agreement_no_ties.n:,}",
        ),
        (
            "Judge verdict changed when answer order was swapped",
            pct(pos.rate),
            f"{pct(pos.lo)}–{pct(pos.hi)}",
            f"{pos.n:,} pairs",
        ),
    ]
    rows += [
        (
            f"HelpSteer2 annotator α, {a.attribute}",
            num(a.alpha.value),
            _ci(a.alpha, "num"),
            f"{a.n_items:,} responses",
        )
        for a in summary.rater_reliability
    ]
    lines = ["| Measure | Value | 95% CI | n |", "|---|---|---|---|"]
    lines += [f"| {m} | {v} | {c} | {n} |" for m, v, c, n in rows]
    lines.append("")
    lines.append(
        f"Generated from `artefacts/summary.json` (seed {summary.manifest.seed}, "
        f"{summary.manifest.n_boot:,} bootstrap draws; MT-Bench intervals resample "
        f"the {jh.n_questions} questions)."
    )
    return "\n".join(lines)


def update_readme(readme: Path, summary: Summary) -> None:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{results_markdown(summary)}\n{END}{tail}", encoding="utf-8")
