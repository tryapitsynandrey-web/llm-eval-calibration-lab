"""Chance-corrected agreement between raters.

Undefined statistics (no variation to correct for) return ``nan`` with a
RuntimeWarning instead of 1.0, because a resample of all-tie items says
nothing about reliability.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Weights = Literal["linear", "quadratic"] | None
Level = Literal["nominal", "ordinal", "interval"]

_FloatArray = NDArray[np.float64]


def _undefined(what: str) -> float:
    warnings.warn(
        f"{what} is undefined: the ratings show no variation", RuntimeWarning, stacklevel=3
    )
    return math.nan


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    if len(a) != len(b):
        raise ValueError(f"rating vectors differ in length: {len(a)} != {len(b)}")
    if not a:
        raise ValueError("no ratings")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohen_kappa(
    a: Sequence[Hashable] | NDArray[np.generic],
    b: Sequence[Hashable] | NDArray[np.generic],
    labels: Sequence[Hashable] | None = None,
    weights: Weights = None,
) -> float:
    """Cohen's kappa for two raters; ``labels`` order defines ordinal distance."""
    a_list: list[Hashable] = list(a)  # pyright: ignore[reportUnknownArgumentType]
    b_list: list[Hashable] = list(b)  # pyright: ignore[reportUnknownArgumentType]
    if len(a_list) != len(b_list):
        raise ValueError(f"rating vectors differ in length: {len(a_list)} != {len(b_list)}")
    if not a_list:
        raise ValueError("no ratings")
    cats = list(labels) if labels is not None else sorted(set(a_list) | set(b_list), key=str)
    index = {c: i for i, c in enumerate(cats)}
    try:
        ia = np.fromiter((index[x] for x in a_list), dtype=np.intp, count=len(a_list))
        ib = np.fromiter((index[x] for x in b_list), dtype=np.intp, count=len(b_list))
    except KeyError as exc:
        raise ValueError(f"rating {exc.args[0]!r} is not in labels {cats!r}") from None

    k = len(cats)
    observed = np.zeros((k, k))
    np.add.at(observed, (ia, ib), 1.0)
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))

    dist = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / max(k - 1, 1)
    if weights is None:
        w = (dist > 0).astype(float)
    elif weights == "linear":
        w = dist
    else:
        w = dist**2

    disagreement_expected = float((w * expected).sum())
    if disagreement_expected == 0.0:
        return _undefined("kappa")
    return 1.0 - float((w * observed).sum()) / disagreement_expected


def _delta_squared(values: _FloatArray, n_c: _FloatArray, level: Level) -> _FloatArray:
    if level == "nominal":
        return (np.subtract.outer(values, values) != 0).astype(float)
    if level == "interval":
        return np.subtract.outer(values, values) ** 2
    # ordinal: distance is the mass of ranks between two values (Krippendorff 2011)
    cum = np.cumsum(n_c)
    lo = np.minimum.outer(np.arange(len(values)), np.arange(len(values)))
    hi = np.maximum.outer(np.arange(len(values)), np.arange(len(values)))
    between = cum[hi] - cum[lo] + n_c[lo]
    return (between - (n_c[lo] + n_c[hi]) / 2.0) ** 2


def krippendorff_alpha(reliability: _FloatArray, level: Level) -> float:
    """Krippendorff's alpha for a raters x units matrix with ``nan`` as missing."""
    data = np.asarray(reliability, dtype=float)
    if data.ndim != 2:
        raise ValueError("reliability data must be a 2-D raters x units array")
    present = ~np.isnan(data)
    values = np.unique(data[present])
    if values.size == 0:
        raise ValueError("no ratings")

    # units x values count matrix; only units with >= 2 values are pairable
    counts = np.stack([((data == v) & present).sum(axis=0) for v in values], axis=1).astype(float)
    m_u = counts.sum(axis=1)
    pairable = m_u >= 2
    counts, m_u = counts[pairable], m_u[pairable]
    if counts.shape[0] == 0:
        return _undefined("alpha")

    scaled = counts / (m_u - 1.0)[:, None]
    coincidence = counts.T @ scaled - np.diag(scaled.sum(axis=0))
    n_c = coincidence.sum(axis=1)
    n = n_c.sum()
    d2 = _delta_squared(values, n_c, level)

    disagreement_expected = float((np.outer(n_c, n_c) * d2).sum()) / (n * (n - 1.0))
    if disagreement_expected == 0.0:
        return _undefined("alpha")
    disagreement_observed = float((coincidence * d2).sum()) / n
    return 1.0 - disagreement_observed / disagreement_expected
