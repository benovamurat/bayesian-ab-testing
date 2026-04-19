"""Plotting helpers for Bayesian A/B tests.

The two entry points are :func:`plot_posteriors`, which draws the
posterior density curves for every variant currently tracked by a test,
and :func:`plot_decision_evolution`, which draws the evolution of
probability of B beating A and expected loss across a sequential-monitoring
history.

Both functions accept an optional ``ax`` argument so you can compose them
inside a larger figure. They return the axis they drew onto.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .conjugate import BetaBinomialTest, NormalNormalTest
from .decision import DecisionSnapshot


def _posterior_curve(
    test: BetaBinomialTest | NormalNormalTest, variant: str, n_points: int = 500
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x, pdf)`` for a variant's posterior, suitable for plotting."""
    if isinstance(test, BetaBinomialTest):
        a, b = test.posterior(variant)
        lo = float(stats.beta.ppf(1e-4, a, b))
        hi = float(stats.beta.ppf(1 - 1e-4, a, b))
        x = np.linspace(lo, hi, n_points)
        return x, stats.beta.pdf(x, a, b)
    if isinstance(test, NormalNormalTest):
        mu, sigma = test.posterior(variant)
        x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, n_points)
        return x, stats.norm.pdf(x, loc=mu, scale=sigma)
    raise TypeError(f"Unsupported test type: {type(test).__name__}")


def plot_posteriors(
    test: BetaBinomialTest | NormalNormalTest,
    variants: Iterable[str] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Plot posterior densities for the given ``variants`` (default: all)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))

    names = tuple(variants) if variants is not None else test.variants
    if not names:
        raise ValueError("No variants to plot; call update() first.")

    for name in names:
        x, y = _posterior_curve(test, name)
        ax.plot(x, y, label=f"Variant {name}", linewidth=2)
        ax.fill_between(x, y, alpha=0.15)

    ax.set_xlabel("Metric value")
    ax.set_ylabel("Posterior density")
    ax.set_title(title or "Posterior distributions")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    return ax


def plot_decision_evolution(
    history: Sequence[DecisionSnapshot],
    ax: plt.Axes | None = None,
    loss_threshold: float | None = None,
) -> plt.Axes:
    """Plot how ``P(B > A)`` and expected loss evolve over sequential looks.

    The left axis shows probability of B beating A in percent, the right
    axis shows the expected loss of choosing B on the native metric scale.
    If ``loss_threshold`` is supplied, it is drawn as a horizontal line on
    the right axis for reference.
    """
    if not history:
        raise ValueError("history must contain at least one snapshot")

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))

    steps = [h.step for h in history]
    p_b = [h.p_b_beats_a * 100 for h in history]
    loss_b = [h.expected_loss_b for h in history]

    left = ax
    left.plot(steps, p_b, marker="o", color="#1e3a5f", label="P(B > A), %")
    left.set_xlabel("Interim look")
    left.set_ylabel("P(B > A) [%]", color="#1e3a5f")
    left.set_ylim(0, 100)
    left.tick_params(axis="y", labelcolor="#1e3a5f")
    left.grid(True, alpha=0.3)

    right = ax.twinx()
    right.plot(steps, loss_b, marker="s", color="#c0392b", label="Expected loss(B)")
    right.set_ylabel("Expected loss of choosing B", color="#c0392b")
    right.tick_params(axis="y", labelcolor="#c0392b")

    if loss_threshold is not None:
        right.axhline(
            loss_threshold,
            color="#c0392b",
            linestyle="--",
            alpha=0.6,
            label=f"Loss threshold = {loss_threshold}",
        )

    ax.set_title("Sequential-monitoring decision trace")
    return ax


__all__ = ["plot_posteriors", "plot_decision_evolution"]
