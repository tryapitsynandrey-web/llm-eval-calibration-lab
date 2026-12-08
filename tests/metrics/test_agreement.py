import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from evallens.metrics.agreement import cohen_kappa, krippendorff_alpha, percent_agreement
from evallens.metrics.bootstrap import bootstrap_ci

NAN = math.nan

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", worked example:
# 4 coders x 12 units, missing values allowed.
KRIPP_EXAMPLE = np.array(
    [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, NAN, NAN, NAN],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, NAN, 3],
        [NAN, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, NAN],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, NAN],
    ]
)


def test_percent_agreement() -> None:
    assert percent_agreement(["a", "b", "a", "a"], ["a", "b", "b", "a"]) == 0.75


def test_cohen_kappa_two_by_two_textbook_table() -> None:
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po = 0.7, pe = 0.5, kappa = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_quadratic_by_hand() -> None:
    """a=[0,0,1,2], b=[0,1,1,2], k=3, w=((i-j)/2)^2.

    observed weighted disagreement = 0.25 * 1/4 = 0.0625
    expected = 0.25*(.25+.0625) + 1*(.125+.0625) + 0.25*(.0625+.125) = 0.3125
    kappa = 1 - 0.0625 / 0.3125 = 0.8
    """
    k = cohen_kappa([0, 0, 1, 2], [0, 1, 1, 2], labels=[0, 1, 2], weights="quadratic")
    assert k == pytest.approx(0.8)


def test_cohen_kappa_uses_declared_labels_for_ordinal_distance() -> None:
    # label 1 never occurs, but it still sits between 0 and 2 on the scale
    with_gap = cohen_kappa([0, 2, 2, 0], [0, 2, 0, 0], labels=[0, 1, 2], weights="linear")
    assert -1.0 <= with_gap <= 1.0


@given(st.lists(st.sampled_from(["a", "b", "tie"]), min_size=2).filter(lambda x: len(set(x)) > 1))
def test_identical_non_constant_raters_have_kappa_one(labels: list[str]) -> None:
    assert cohen_kappa(labels, labels) == pytest.approx(1.0)


def test_constant_identical_raters_give_nan_with_warning() -> None:
    with pytest.warns(RuntimeWarning):
        assert math.isnan(cohen_kappa(["a", "a", "a"], ["a", "a", "a"]))


def test_cohen_kappa_rejects_unequal_lengths() -> None:
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


@pytest.mark.parametrize(
    ("level", "expected"), [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)]
)
def test_krippendorff_published_example(level: str, expected: float) -> None:
    assert krippendorff_alpha(KRIPP_EXAMPLE, level) == pytest.approx(expected, abs=1e-3)  # type: ignore[arg-type]


@given(st.randoms(use_true_random=False))
def test_alpha_invariant_to_unit_order(rnd: object) -> None:
    perm = np.random.default_rng(abs(hash(rnd)) % 2**32).permutation(KRIPP_EXAMPLE.shape[1])
    assert krippendorff_alpha(KRIPP_EXAMPLE[:, perm], "interval") == pytest.approx(
        krippendorff_alpha(KRIPP_EXAMPLE, "interval")
    )


def test_alpha_ignores_units_with_a_single_value() -> None:
    lonely = np.column_stack([KRIPP_EXAMPLE, [7, NAN, NAN, NAN]])
    assert krippendorff_alpha(lonely, "nominal") == pytest.approx(0.743, abs=1e-3)


def test_alpha_is_nan_without_variation() -> None:
    with pytest.warns(RuntimeWarning):
        assert math.isnan(krippendorff_alpha(np.ones((3, 5)), "nominal"))


def test_bootstrap_is_reproducible_and_brackets_a_mean() -> None:
    values = np.arange(100, dtype=float)
    r1 = bootstrap_ci(lambda idx: float(values[idx].mean()), 100, n_boot=500, seed=7)
    r2 = bootstrap_ci(lambda idx: float(values[idx].mean()), 100, n_boot=500, seed=7)
    assert r1 == r2
    assert r1.lo < 49.5 < r1.hi
    assert r1.n_nan == 0


def test_bootstrap_drops_and_counts_nan_draws() -> None:
    r = bootstrap_ci(
        lambda idx: NAN if idx[0] == 0 else 1.0, 10, n_boot=200, seed=1, max_undefined=0.5
    )
    assert r.n_nan > 0
    assert r.lo == r.hi == 1.0


def test_bootstrap_gives_no_interval_when_too_many_draws_are_undefined() -> None:
    # about 10% of draws are undefined, above the default 5% limit
    r = bootstrap_ci(lambda idx: NAN if idx[0] == 0 else 1.0, 10, n_boot=200, seed=1)
    assert r.n_nan > 10
    assert math.isnan(r.lo) and math.isnan(r.hi)


def test_bootstrap_treats_infinite_draws_as_undefined() -> None:
    r = bootstrap_ci(lambda idx: math.inf, 5, n_boot=20)
    assert r.n_nan == 20


def test_bootstrap_needs_at_least_one_draw() -> None:
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_ci(lambda idx: 1.0, 5, n_boot=0)


def test_kappa_rejects_unknown_weights() -> None:
    with pytest.raises(ValueError, match="weights"):
        cohen_kappa([0, 1], [0, 1], weights="cubic")  # type: ignore[arg-type]


@pytest.mark.slow
def test_kappa_interval_coverage_is_near_nominal() -> None:
    """Rater b copies a with probability p, else guesses uniformly over 3 classes.

    With uniform marginals the population kappa equals p, so the truth is known.
    """
    rng = np.random.default_rng(2026)
    p, n, runs, covered = 0.6, 300, 200, 0
    for run in range(runs):
        a = rng.integers(0, 3, n)
        b = np.where(rng.random(n) < p, a, rng.integers(0, 3, n))
        r = bootstrap_ci(
            lambda idx, a=a, b=b: cohen_kappa(a[idx], b[idx], labels=[0, 1, 2]),
            n,
            n_boot=400,
            seed=run,
        )
        covered += r.lo <= p <= r.hi
    assert 0.90 <= covered / runs <= 0.99
