"""Tests for the decision-rule module."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_ab_testing import (
    BetaBinomialTest,
    decide,
    expected_loss,
    hdi,
    prob_b_beats_a,
)
from bayesian_ab_testing.decision import prob_b_beats_a_normal_approx


def test_expected_loss_is_non_negative():
    rng = np.random.default_rng(seed=1)
    a = rng.beta(30, 970, size=50_000)
    b = rng.beta(32, 968, size=50_000)
    loss_a, loss_b = expected_loss(a, b)
    assert loss_a >= 0
    assert loss_b >= 0


def test_expected_loss_complementarity():
    """loss_a + loss_b = E|a - b|."""
    rng = np.random.default_rng(seed=2)
    a = rng.beta(50, 950, size=100_000)
    b = rng.beta(55, 945, size=100_000)
    loss_a, loss_b = expected_loss(a, b)
    mean_abs_diff = float(np.abs(a - b).mean())
    assert loss_a + loss_b == pytest.approx(mean_abs_diff, rel=1e-6)


def test_prob_b_beats_a_symmetric_case():
    """Two identical posteriors give P(B > A) ~= 0.5."""
    rng = np.random.default_rng(seed=3)
    a = rng.beta(50, 450, size=200_000)
    b = rng.beta(50, 450, size=200_000)
    p = prob_b_beats_a(a, b)
    assert p == pytest.approx(0.5, abs=0.01)


def test_normal_approx_matches_mc_on_large_n():
    rng = np.random.default_rng(seed=4)
    a = rng.beta(500, 9_500, size=200_000)
    b = rng.beta(550, 9_450, size=200_000)
    p_mc = prob_b_beats_a(a, b)

    # With n large, Beta posteriors are approximately Normal.
    from bayesian_ab_testing.conjugate import BetaBinomialTest

    t = BetaBinomialTest()
    t.update("A", successes=499, trials=9_999)
    t.update("B", successes=549, trials=9_999)
    alpha_a, beta_a = t.posterior("A")
    alpha_b, beta_b = t.posterior("B")
    mean_a = alpha_a / (alpha_a + beta_a)
    mean_b = alpha_b / (alpha_b + beta_b)
    var_a = (alpha_a * beta_a) / (
        (alpha_a + beta_a) ** 2 * (alpha_a + beta_a + 1)
    )
    var_b = (alpha_b * beta_b) / (
        (alpha_b + beta_b) ** 2 * (alpha_b + beta_b + 1)
    )
    p_norm = prob_b_beats_a_normal_approx(mean_a, var_a, mean_b, var_b)

    assert abs(p_mc - p_norm) < 0.02


def test_decide_continue_when_posteriors_overlap():
    """Tiny sample size, tiny observed lift: we must not declare a winner yet."""
    test = BetaBinomialTest()
    test.update("A", successes=50, trials=1_000)
    test.update("B", successes=52, trials=1_000)
    result = decide(test, loss_threshold=1e-4, random_state=0)
    assert result["winner"] == "continue"


def test_decide_picks_b_when_b_dominates():
    test = BetaBinomialTest()
    test.update("A", successes=500, trials=10_000)  # 5.0%
    test.update("B", successes=1500, trials=10_000)  # 15.0%
    result = decide(test, loss_threshold=0.001, random_state=0)
    assert result["winner"] == "B"
    assert result["p_b_beats_a"] > 0.99
    assert result["expected_loss_b"] < result["expected_loss_a"]


def test_decide_picks_a_when_a_dominates():
    test = BetaBinomialTest()
    test.update("A", successes=1500, trials=10_000)  # 15.0%
    test.update("B", successes=500, trials=10_000)  # 5.0%
    result = decide(test, loss_threshold=0.001, random_state=0)
    assert result["winner"] == "A"
    assert result["p_b_beats_a"] < 0.01


def test_decide_returns_credible_interval_for_diff():
    test = BetaBinomialTest()
    test.update("A", successes=500, trials=10_000)
    test.update("B", successes=550, trials=10_000)
    result = decide(test, random_state=0)
    lo, hi = result["credible_interval_diff"]
    assert lo < hi
    # Point estimate of (B - A) is about 0.005; interval should bracket it.
    assert lo < 0.005 < hi


def test_hdi_rejects_bad_credibility():
    with pytest.raises(ValueError):
        hdi(np.array([1.0, 2.0, 3.0]), credibility=0.0)
    with pytest.raises(ValueError):
        hdi(np.array([1.0, 2.0, 3.0]), credibility=1.0)


def test_hdi_handles_degenerate_input():
    with pytest.raises(ValueError):
        hdi(np.array([]), credibility=0.95)


def test_prob_b_beats_a_requires_non_empty_samples():
    with pytest.raises(ValueError):
        prob_b_beats_a(np.array([]), np.array([]))
