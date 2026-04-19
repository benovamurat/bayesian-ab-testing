"""Tests for the conjugate models."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from bayesian_ab_testing import BetaBinomialTest, NormalNormalTest
from bayesian_ab_testing.decision import prob_b_beats_a


def test_beta_binomial_posterior_matches_conjugate_math():
    test = BetaBinomialTest(prior_alpha=2.0, prior_beta=3.0)
    test.update("A", successes=7, trials=10)
    a, b = test.posterior("A")
    assert a == pytest.approx(2.0 + 7)
    assert b == pytest.approx(3.0 + 3)  # failures = trials - successes = 3


def test_beta_binomial_update_is_additive():
    one_shot = BetaBinomialTest()
    one_shot.update("A", successes=30, trials=100)

    incremental = BetaBinomialTest()
    incremental.update("A", successes=10, trials=30)
    incremental.update("A", successes=20, trials=70)

    assert one_shot.posterior("A") == incremental.posterior("A")


def test_beta_binomial_rejects_bad_inputs():
    test = BetaBinomialTest()
    with pytest.raises(ValueError):
        test.update("A", successes=-1, trials=10)
    with pytest.raises(ValueError):
        test.update("A", successes=11, trials=10)

    with pytest.raises(ValueError):
        BetaBinomialTest(prior_alpha=0)


def test_beta_binomial_strong_signal():
    """With a big effect and big n, P(B > A) should be essentially 1."""
    test = BetaBinomialTest()
    test.update("A", successes=int(0.05 * 10_000), trials=10_000)
    test.update("B", successes=int(0.15 * 10_000), trials=10_000)

    samples_a = test.sample("A", n=200_000, random_state=0)
    samples_b = test.sample("B", n=200_000, random_state=1)
    assert prob_b_beats_a(samples_a, samples_b) > 0.99


def test_beta_binomial_credible_interval_covers_true_rate():
    """Across many synthetic experiments, the 95% CI should cover the truth ~95% of the time."""
    rng = np.random.default_rng(seed=11)
    true_rate = 0.3
    covered = 0
    trials = 500
    for _ in range(trials):
        k = int(rng.binomial(1000, true_rate))
        test = BetaBinomialTest()
        test.update("A", successes=k, trials=1000)
        lo, hi = test.credible_interval("A", credibility=0.95)
        if lo <= true_rate <= hi:
            covered += 1
    # With a weakly informative prior and n=1000, coverage should be close to nominal.
    assert 0.90 <= covered / trials <= 0.99


def test_beta_binomial_hdi_coverage_on_known_beta():
    """The HDI of samples from Beta(a,b) should cover nominal credibility."""
    from bayesian_ab_testing import hdi

    rng = np.random.default_rng(seed=7)
    samples = rng.beta(30, 70, size=200_000)
    lo, hi = hdi(samples, credibility=0.95)
    in_interval = ((samples >= lo) & (samples <= hi)).mean()
    assert in_interval == pytest.approx(0.95, abs=0.01)
    # HDI should be no wider than the equal-tailed interval for a unimodal posterior.
    eq_lo, eq_hi = np.percentile(samples, [2.5, 97.5])
    assert (hi - lo) <= (eq_hi - eq_lo) + 1e-3


def test_beta_binomial_posterior_mean_matches_formula():
    test = BetaBinomialTest(prior_alpha=1, prior_beta=1)
    test.update("A", successes=40, trials=200)
    # Posterior mean of Beta(41, 161) is 41/202.
    assert test.posterior_mean("A") == pytest.approx(41 / 202)


def test_normal_normal_update_matches_closed_form():
    test = NormalNormalTest(prior_mu=0.0, prior_sigma=10.0, known_variance=4.0)
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    test.update("A", observations=obs)

    prior_precision = 1 / 100.0
    data_precision = obs.size / 4.0
    expected_precision = prior_precision + data_precision
    expected_mu = (
        0.0 * prior_precision + obs.sum() / 4.0
    ) / expected_precision
    expected_sigma = 1.0 / math.sqrt(expected_precision)

    mu, sigma = test.posterior("A")
    assert mu == pytest.approx(expected_mu)
    assert sigma == pytest.approx(expected_sigma)


def test_normal_normal_sequential_equals_batch():
    batch = NormalNormalTest(prior_mu=0, prior_sigma=5, known_variance=1)
    batch.update("A", observations=np.array([0.1, -0.2, 0.3, 0.05]))

    seq = NormalNormalTest(prior_mu=0, prior_sigma=5, known_variance=1)
    for x in [0.1, -0.2, 0.3, 0.05]:
        seq.update("A", observations=np.array([x]))

    mu_b, sig_b = batch.posterior("A")
    mu_s, sig_s = seq.posterior("A")
    assert mu_b == pytest.approx(mu_s, rel=1e-10)
    assert sig_b == pytest.approx(sig_s, rel=1e-10)


def test_normal_normal_credible_interval_matches_scipy():
    test = NormalNormalTest(prior_mu=0, prior_sigma=1, known_variance=1)
    test.update("A", observations=np.ones(100))
    mu, sigma = test.posterior("A")
    lo, hi = test.credible_interval("A", credibility=0.9)
    assert lo == pytest.approx(stats.norm.ppf(0.05, loc=mu, scale=sigma))
    assert hi == pytest.approx(stats.norm.ppf(0.95, loc=mu, scale=sigma))


def test_normal_normal_rejects_bad_inputs():
    with pytest.raises(ValueError):
        NormalNormalTest(prior_mu=0, prior_sigma=-1, known_variance=1)
    with pytest.raises(ValueError):
        NormalNormalTest(prior_mu=0, prior_sigma=1, known_variance=0)
