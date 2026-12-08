"""Result models shared by the analyses, the summary artefact and the report.

``None`` stands for an undefined statistic (``nan``), because JSON has no NaN.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from evallens.metrics.bootstrap import BootstrapResult


def _finite(x: float) -> float | None:
    return None if math.isnan(x) else x


class Estimate(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float | None
    lo: float | None
    hi: float | None
    n: int

    @classmethod
    def of(cls, value: float, ci: BootstrapResult, n: int) -> Estimate:
        return cls(value=_finite(value), lo=_finite(ci.lo), hi=_finite(ci.hi), n=n)


class JudgeHuman(BaseModel):
    model_config = ConfigDict(frozen=True)

    n: int
    n_questions: int
    raw_agreement: Estimate
    kappa: Estimate
    raw_agreement_no_ties: Estimate
    confusion: list[list[int]]


class HumanRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_pairs: int
    n_items: int
    n_questions: int
    n_conflicting_repeats: int
    raw_agreement: Estimate
    kappa: Estimate


class KappaGap(BaseModel):
    """Judge-expert minus expert-expert kappa on items both can be computed for."""

    model_config = ConfigDict(frozen=True)

    n_items: int
    judge_kappa: Estimate
    expert_kappa: Estimate
    difference: Estimate


class Rate(BaseModel):
    model_config = ConfigDict(frozen=True)

    k: int
    n: int
    rate: float
    lo: float
    hi: float


class AttributeAlpha(BaseModel):
    model_config = ConfigDict(frozen=True)

    attribute: str
    n_items: int
    alpha: Estimate
