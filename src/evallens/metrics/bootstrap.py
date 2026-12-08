"""Percentile bootstrap over resampling units (items or clusters), so paired ratings stay paired."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BootstrapResult:
    lo: float
    hi: float
    n_nan: int


def bootstrap_ci(
    stat: Callable[[NDArray[np.intp]], float],
    n_items: int,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    max_undefined: float = 0.05,
) -> BootstrapResult:
    """Percentile interval; nan when more than ``max_undefined`` of draws are undefined."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if n_items < 1:
        raise ValueError("need at least one item")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    rng = np.random.default_rng(seed)
    # undefined draws are counted in n_nan; one warning per draw would only be noise
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        draws = np.array(
            [stat(rng.integers(0, n_items, n_items)) for _ in range(n_boot)], dtype=float
        )
    finite = draws[np.isfinite(draws)]
    n_nan = int(draws.size - finite.size)
    if finite.size == 0 or n_nan > max_undefined * draws.size:
        return BootstrapResult(math.nan, math.nan, n_nan)
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    return BootstrapResult(float(lo), float(hi), n_nan)
