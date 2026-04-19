"""Conjugate Bayesian models for A/B testing.

Two models are provided:

* :class:`BetaBinomialTest` for binary outcomes (conversion rate, click
  through rate, etc.). Uses a Beta prior which is conjugate to the Binomial
  likelihood, so the posterior has a closed form.
* :class:`NormalNormalTest` for continuous outcomes with known observation
  variance (for example revenue per user after log transformation). Uses a
  Normal prior which is conjugate to the Normal likelihood with known
  variance.

Both classes track an arbitrary number of named variants. A variant is
created implicitly the first time you call ``update`` for it. All posterior
access goes through ``posterior`` (returns an ``(a, b)`` or ``(mu, sigma)``
tuple) and ``sample`` (returns an ``ndarray`` of Monte Carlo draws).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
from scipy import stats


@dataclass
class BetaBinomialTest:
    """Bayesian A/B test with a Beta prior and Binomial likelihood.

    The posterior for a single variant after observing ``s`` successes in
    ``n`` trials is ``Beta(alpha_prior + s, beta_prior + n - s)``. The
    update is analytical and idempotent: calling ``update`` twice with
    ``(s1, n1)`` and ``(s2, n2)`` is the same as calling it once with
    ``(s1 + s2, n1 + n2)``.

    Parameters
    ----------
    prior_alpha:
        Alpha parameter of the Beta prior. Default ``1.0`` (uniform prior).
    prior_beta:
        Beta parameter of the Beta prior. Default ``1.0`` (uniform prior).

    Examples
    --------
    >>> t = BetaBinomialTest()
    >>> t.update("A", successes=30, trials=1000)
    >>> t.update("B", successes=45, trials=1050)
    >>> a_alpha, a_beta = t.posterior("A")
    >>> round(a_alpha / (a_alpha + a_beta), 4)
    0.031
    """

    prior_alpha: float = 1.0
    prior_beta: float = 1.0
    _params: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prior_alpha <= 0 or self.prior_beta <= 0:
            raise ValueError("prior_alpha and prior_beta must be positive")

    def _ensure(self, variant: str) -> None:
        if variant not in self._params:
            self._params[variant] = (float(self.prior_alpha), float(self.prior_beta))

    @property
    def variants(self) -> Tuple[str, ...]:
        """Return the names of all variants that have been observed so far."""
        return tuple(self._params.keys())

    def update(self, variant: str, successes: int, trials: int) -> None:
        """Fold new evidence into the posterior for ``variant``.

        Parameters
        ----------
        variant:
            Name of the variant (any hashable string, commonly ``"A"``,
            ``"B"``, ``"control"``, ``"treatment"``).
        successes:
            Number of conversions observed in this batch. Must satisfy
            ``0 <= successes <= trials``.
        trials:
            Number of exposures observed in this batch.
        """
        if trials < 0 or successes < 0:
            raise ValueError("successes and trials must be non-negative")
        if successes > trials:
            raise ValueError("successes cannot exceed trials")

        self._ensure(variant)
        a, b = self._params[variant]
        self._params[variant] = (a + successes, b + (trials - successes))

    def posterior(self, variant: str) -> Tuple[float, float]:
        """Return the ``(alpha, beta)`` of the current posterior for ``variant``."""
        self._ensure(variant)
        return self._params[variant]

    def posterior_mean(self, variant: str) -> float:
        """Closed-form posterior mean ``alpha / (alpha + beta)``."""
        a, b = self.posterior(variant)
        return a / (a + b)

    def sample(self, variant: str, n: int = 100_000, random_state: int | None = None) -> np.ndarray:
        """Draw ``n`` Monte Carlo samples from the posterior of ``variant``."""
        a, b = self.posterior(variant)
        rng = np.random.default_rng(random_state)
        return rng.beta(a, b, size=n)

    def credible_interval(
        self, variant: str, credibility: float = 0.95
    ) -> Tuple[float, float]:
        """Closed-form equal-tailed credible interval from the Beta CDF."""
        if not 0 < credibility < 1:
            raise ValueError("credibility must be in (0, 1)")
        a, b = self.posterior(variant)
        lo = float(stats.beta.ppf((1 - credibility) / 2, a, b))
        hi = float(stats.beta.ppf(1 - (1 - credibility) / 2, a, b))
        return lo, hi


@dataclass
class NormalNormalTest:
    """Bayesian A/B test for continuous outcomes with known variance.

    The posterior for a variant after observing samples ``x_1, ..., x_n``
    with known observation variance ``known_variance`` is

    ::

        precision_post = 1 / prior_sigma^2 + n / known_variance
        mean_post = (prior_mu / prior_sigma^2 + sum(x) / known_variance) / precision_post
        sigma_post = 1 / sqrt(precision_post)

    The ``known_variance`` is usually taken from historical data; the model
    assumes it is fixed and known, which is a reasonable approximation when
    you have plenty of prior observations to estimate it from. If you need
    to treat variance as unknown, move to a Normal-Inverse-Gamma prior or a
    Student-t likelihood; both are out of scope for this package.

    Parameters
    ----------
    prior_mu:
        Mean of the Normal prior on the variant mean.
    prior_sigma:
        Standard deviation of the Normal prior on the variant mean.
    known_variance:
        Variance of individual observations, assumed known and constant
        across variants.
    """

    prior_mu: float
    prior_sigma: float
    known_variance: float
    _params: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prior_sigma <= 0:
            raise ValueError("prior_sigma must be positive")
        if self.known_variance <= 0:
            raise ValueError("known_variance must be positive")

    def _ensure(self, variant: str) -> None:
        if variant not in self._params:
            self._params[variant] = (float(self.prior_mu), float(self.prior_sigma))

    @property
    def variants(self) -> Tuple[str, ...]:
        return tuple(self._params.keys())

    def update(self, variant: str, observations: np.ndarray) -> None:
        """Fold a batch of continuous observations into the posterior."""
        obs = np.asarray(observations, dtype=float).ravel()
        if obs.size == 0:
            return

        self._ensure(variant)
        mu, sigma = self._params[variant]
        prior_precision = 1.0 / (sigma ** 2)
        data_precision = obs.size / self.known_variance

        post_precision = prior_precision + data_precision
        post_mu = (
            mu * prior_precision + obs.sum() / self.known_variance
        ) / post_precision
        post_sigma = 1.0 / np.sqrt(post_precision)
        self._params[variant] = (float(post_mu), float(post_sigma))

    def posterior(self, variant: str) -> Tuple[float, float]:
        """Return ``(mu, sigma)`` of the current Normal posterior."""
        self._ensure(variant)
        return self._params[variant]

    def posterior_mean(self, variant: str) -> float:
        return self.posterior(variant)[0]

    def sample(self, variant: str, n: int = 100_000, random_state: int | None = None) -> np.ndarray:
        mu, sigma = self.posterior(variant)
        rng = np.random.default_rng(random_state)
        return rng.normal(mu, sigma, size=n)

    def credible_interval(
        self, variant: str, credibility: float = 0.95
    ) -> Tuple[float, float]:
        if not 0 < credibility < 1:
            raise ValueError("credibility must be in (0, 1)")
        mu, sigma = self.posterior(variant)
        lo = float(stats.norm.ppf((1 - credibility) / 2, loc=mu, scale=sigma))
        hi = float(stats.norm.ppf(1 - (1 - credibility) / 2, loc=mu, scale=sigma))
        return lo, hi
