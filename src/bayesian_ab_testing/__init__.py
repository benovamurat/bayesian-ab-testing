"""Bayesian A/B testing for conversion-rate experiments.

This package provides conjugate Beta-Binomial and Normal-Normal models,
Monte Carlo decision rules based on probability of being best and expected
loss, and plotting helpers for posterior visualisation.

The public surface is intentionally small: a couple of test classes, a
handful of decision functions, and two plotters. For the underlying theory
and motivation, see the companion article at
https://productphilosophy.com/articles/bayesian-ab-testing-practice.
"""

from .conjugate import BetaBinomialTest, NormalNormalTest
from .decision import (
    decide,
    expected_loss,
    hdi,
    prob_b_beats_a,
)
from .plots import plot_decision_evolution, plot_posteriors

__version__ = "0.1.0"

__all__ = [
    "BetaBinomialTest",
    "NormalNormalTest",
    "prob_b_beats_a",
    "expected_loss",
    "hdi",
    "decide",
    "plot_posteriors",
    "plot_decision_evolution",
    "__version__",
]
