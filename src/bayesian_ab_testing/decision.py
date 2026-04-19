"""Decision rules on top of posterior samples.

The functions in this module take either raw posterior samples (numpy
arrays) or a fitted test object (``BetaBinomialTest`` or
``NormalNormalTest``) and produce the quantities a product team actually
cares about: the probability that B beats A, the expected loss of choosing
either variant, equal-tailed and highest-density credible intervals, and a
consolidated ``decide`` function that recommends ``"A"``, ``"B"``, or
``"continue"`` given a loss tolerance.

The convention throughout is that larger values are better. If you are
minimising a metric (latency, bounce rate), negate it before passing it in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple, TypedDict

import numpy as np
from scipy import stats

from .conjugate import BetaBinomialTest, NormalNormalTest


class DecisionResult(TypedDict):
    """Structured return value of :func:`decide`."""

    winner: Literal["A", "B", "continue"]
    p_b_beats_a: float
    expected_loss_a: float
    expected_loss_b: float
    credible_interval_diff: Tuple[float, float]


def prob_b_beats_a(samples_a: np.ndarray, samples_b: np.ndarray) -> float:
    """Estimate :math:`P(\\theta_B > \\theta_A \\mid \\mathcal{D})` by Monte Carlo.

    Both inputs should be independent posterior draws, aligned in length.
    If they differ in length, they are truncated to the shorter one so the
    comparison is elementwise.
    """
    a = np.asarray(samples_a).ravel()
    b = np.asarray(samples_b).ravel()
    n = min(a.size, b.size)
    if n == 0:
        raise ValueError("posterior sample arrays must be non-empty")
    return float((b[:n] > a[:n]).mean())


def prob_b_beats_a_normal_approx(
    mean_a: float, var_a: float, mean_b: float, var_b: float
) -> float:
    """Closed-form sanity check against the Monte Carlo estimate.

    Treats the two posteriors as (approximately) Normal and computes the
    probability that a draw from B exceeds a draw from A via the standard
    result that the difference of independent Normals is Normal. Useful as
    an independent check on the MC estimator when sample sizes are large
    and posteriors are well-behaved.
    """
    diff_mean = mean_b - mean_a
    diff_sd = float(np.sqrt(var_a + var_b))
    if diff_sd == 0:
        return 1.0 if diff_mean > 0 else 0.0
    return float(stats.norm.cdf(diff_mean / diff_sd))


def expected_loss(
    samples_a: np.ndarray, samples_b: np.ndarray
) -> Tuple[float, float]:
    """Expected loss of picking A and of picking B.

    For variant X, the expected loss is the posterior expectation of
    :math:`\\max(\\theta_{\\text{other}} - \\theta_X, 0)`, i.e. how much
    metric you leave on the table if you pick X and it turns out to be the
    worse variant. Both returned values are non-negative.
    """
    a = np.asarray(samples_a).ravel()
    b = np.asarray(samples_b).ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    loss_a = float(np.maximum(b - a, 0).mean())
    loss_b = float(np.maximum(a - b, 0).mean())
    return loss_a, loss_b


def hdi(samples: np.ndarray, credibility: float = 0.95) -> Tuple[float, float]:
    """Highest-density interval (HDI) for a 1-D sample array.

    For unimodal posteriors the HDI is the shortest interval containing
    ``credibility`` of the mass. This implementation uses the
    Chen-Shao algorithm on sorted samples: slide a window of size
    ``credibility * N`` across the sorted array and return the window with
    the smallest width. Runs in O(N log N) (dominated by the sort).
    """
    if not 0 < credibility < 1:
        raise ValueError("credibility must be in (0, 1)")
    x = np.sort(np.asarray(samples).ravel())
    n = x.size
    if n == 0:
        raise ValueError("samples must be non-empty")

    window = int(np.floor(credibility * n))
    if window == n:
        return float(x[0]), float(x[-1])
    if window < 1:
        window = 1

    widths = x[window:] - x[: n - window]
    idx = int(np.argmin(widths))
    return float(x[idx]), float(x[idx + window])


def _variant_samples(
    test: BetaBinomialTest | NormalNormalTest,
    variant: str,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw samples from a variant's posterior using the provided RNG."""
    if isinstance(test, BetaBinomialTest):
        a, b = test.posterior(variant)
        return rng.beta(a, b, size=n_samples)
    if isinstance(test, NormalNormalTest):
        mu, sigma = test.posterior(variant)
        return rng.normal(mu, sigma, size=n_samples)
    raise TypeError(f"Unsupported test type: {type(test).__name__}")


def decide(
    test: BetaBinomialTest | NormalNormalTest,
    variant_a: str = "A",
    variant_b: str = "B",
    loss_threshold: float = 0.005,
    n_samples: int = 100_000,
    random_state: int | None = None,
) -> DecisionResult:
    """Evaluate whether we can stop the test and declare a winner.

    The rule is the one recommended in the companion article: stop as soon
    as the expected loss of the leading variant drops below
    ``loss_threshold``. Expected loss is on the same scale as the metric,
    so a threshold of ``0.005`` on a conversion-rate test means half a
    percentage point of risk.

    Parameters
    ----------
    test:
        A fitted ``BetaBinomialTest`` or ``NormalNormalTest``.
    variant_a, variant_b:
        Names of the two variants to compare. Default ``"A"`` and ``"B"``.
    loss_threshold:
        Maximum tolerable expected loss for the recommended variant.
    n_samples:
        Number of Monte Carlo draws per variant. ``100_000`` is enough for
        three decimal places of precision on ``p_b_beats_a`` and expected
        loss in typical settings.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    DecisionResult
        Dict with ``winner`` (``"A"``, ``"B"``, or ``"continue"``),
        ``p_b_beats_a``, ``expected_loss_a``, ``expected_loss_b``, and
        ``credible_interval_diff`` (a 95% equal-tailed interval on
        ``theta_B - theta_A``).
    """
    rng = np.random.default_rng(random_state)
    samples_a = _variant_samples(test, variant_a, n_samples, rng)
    samples_b = _variant_samples(test, variant_b, n_samples, rng)

    p_b = prob_b_beats_a(samples_a, samples_b)
    loss_a, loss_b = expected_loss(samples_a, samples_b)
    diff = samples_b - samples_a
    ci_diff = (float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)))

    if p_b >= 0.5 and loss_b <= loss_threshold:
        winner: Literal["A", "B", "continue"] = "B"
    elif p_b < 0.5 and loss_a <= loss_threshold:
        winner = "A"
    else:
        winner = "continue"

    return DecisionResult(
        winner=winner,
        p_b_beats_a=p_b,
        expected_loss_a=loss_a,
        expected_loss_b=loss_b,
        credible_interval_diff=ci_diff,
    )


@dataclass(frozen=True)
class DecisionSnapshot:
    """A single row in a sequential-monitoring history."""

    step: int
    total_a: int
    total_b: int
    p_b_beats_a: float
    expected_loss_a: float
    expected_loss_b: float
    winner: str


__all__ = [
    "DecisionResult",
    "DecisionSnapshot",
    "prob_b_beats_a",
    "prob_b_beats_a_normal_approx",
    "expected_loss",
    "hdi",
    "decide",
]
