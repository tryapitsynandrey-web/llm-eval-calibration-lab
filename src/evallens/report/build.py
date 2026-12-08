"""Render the summary into one self-contained HTML page with inline SVG charts.

Inline SVG instead of a chart library keeps the page small, works offline and
lets every mark carry its own <title> tooltip.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from evallens.analysis.mtbench import LABELS
from evallens.analysis.results import Estimate
from evallens.summary import Summary

# viridis anchor stops; values in between are interpolated in sRGB, which is
# close enough for a 9-cell heatmap that also prints its counts
_VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]
LABEL_NAMES = {"model_a": "Answer A", "model_b": "Answer B", "tie": "Tie"}


def _hex(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def viridis(t: float) -> str:
    t = min(max(t, 0.0), 1.0) * (len(_VIRIDIS) - 1)
    i = min(int(t), len(_VIRIDIS) - 2)
    a, b = _hex(_VIRIDIS[i]), _hex(_VIRIDIS[i + 1])
    f = t - i
    mixed = (round(x + (y - x) * f) for x, y in zip(a, b, strict=True))
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def ink_on(fill: str) -> str:
    r, g, b = _hex(fill)
    return "#111827" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 140 else "#ffffff"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


@dataclass(frozen=True)
class Cell:
    x: int
    y: int
    count: int
    fill: str
    ink: str
    tip: str


@dataclass(frozen=True)
class Dot:
    label: str
    y: int
    cx: float | None
    x_lo: float | None
    x_hi: float | None
    tip: str


def confusion_cells(confusion: list[list[int]], size: int = 96) -> list[Cell]:
    total = sum(map(sum, confusion)) or 1
    peak = max(max(row) for row in confusion) or 1
    cells: list[Cell] = []
    for r, row in enumerate(confusion):
        for c, count in enumerate(row):
            fill = viridis(count / peak)
            tip = (
                f"Judge: {LABEL_NAMES[LABELS[r]]}, expert: {LABEL_NAMES[LABELS[c]]} — "
                f"{count} verdicts ({count / total:.1%})"
            )
            cells.append(Cell(c * size, r * size, count, fill, ink_on(fill), tip))
    return cells


def alpha_dots(summary: Summary, width: int = 100, row: int = 40) -> list[Dot]:
    """Positions in percent of the track width, so the plot reflows on any screen."""

    def x(v: float | None) -> float | None:
        return None if v is None else round(max(0.0, min(v, 1.0)) * width, 1)

    dots: list[Dot] = []
    for i, a in enumerate(summary.rater_reliability):
        e = a.alpha
        ci = f"95% CI {num(e.lo)}–{num(e.hi)}"
        tip = f"{a.attribute}: α = {num(e.value)} ({ci}, n = {a.n_items:,})"
        dots.append(Dot(a.attribute, i * row + row // 2, x(e.value), x(e.lo), x(e.hi), tip))
    return dots


def standing(judge: Estimate, reference: Estimate) -> str:
    """Where the judge's kappa sits against the expert reference, by interval overlap."""
    if None in (judge.lo, judge.hi, reference.lo, reference.hi):
        return "unknown"
    assert judge.lo is not None and judge.hi is not None
    assert reference.lo is not None and reference.hi is not None
    if judge.hi < reference.lo:
        return "behind"
    if judge.lo > reference.hi:
        return "ahead"
    return "level"


def tie_disagreement_share(confusion: list[list[int]]) -> float | None:
    """Share of judge-expert disagreements in which one side said tie."""
    tie = LABELS.index("tie")
    off = [(r, c, v) for r, row in enumerate(confusion) for c, v in enumerate(row) if r != c]
    total = sum(v for _, _, v in off)
    return sum(v for r, c, v in off if tie in (r, c)) / total if total else None


def context(summary: Summary) -> dict[str, object]:
    jh, ref = summary.judge_vs_human, summary.human_reference
    alphas = [a.alpha.value for a in summary.rater_reliability if a.alpha.value is not None]
    return {
        "s": summary,
        "jh": jh,
        "ref": ref,
        "pos": summary.position_inconsistency,
        "labels": [LABEL_NAMES[x] for x in LABELS],
        "cells": confusion_cells(jh.confusion),
        "dots": alpha_dots(summary),
        "standing": standing(jh.kappa, ref.kappa),
        "tie_disagreement_share": tie_disagreement_share(jh.confusion),
        "mean_alpha": sum(alphas) / len(alphas) if alphas else None,
    }


def render(summary: Summary) -> str:
    env = Environment(
        loader=PackageLoader("evallens.report", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = pct
    env.filters["num"] = num
    return env.get_template("index.html.j2").render(**context(summary))


def build_report(summary: Summary, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(summary), encoding="utf-8")
    return out
