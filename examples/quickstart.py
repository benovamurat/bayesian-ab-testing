"""End-to-end Beta-Binomial quickstart on synthetic data.

Run me directly:

::

    python examples/quickstart.py

The script simulates a two-variant conversion experiment, updates the
posteriors in a single batch, prints a summary, and writes a PNG plot of
the posteriors to ``figures/posteriors.png`` if matplotlib is available.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from bayesian_ab_testing import (
    BetaBinomialTest,
    decide,
    hdi,
    plot_posteriors,
)


def simulate(n: int, conversion_rate: float, rng: np.random.Generator) -> tuple[int, int]:
    """Return (successes, trials) drawn from a Binomial with the given rate."""
    successes = int(rng.binomial(n, conversion_rate))
    return successes, n


def main() -> None:
    rng = np.random.default_rng(seed=42)

    # Synthetic ground truth: B is genuinely better by ~1pp absolute.
    n_per_arm = 10_000
    cr_a_true = 0.10
    cr_b_true = 0.11

    s_a, n_a = simulate(n_per_arm, cr_a_true, rng)
    s_b, n_b = simulate(n_per_arm, cr_b_true, rng)

    # Weakly informative Beta(1, 1) prior: uniform on [0, 1].
    test = BetaBinomialTest(prior_alpha=1.0, prior_beta=1.0)
    test.update("A", successes=s_a, trials=n_a)
    test.update("B", successes=s_b, trials=n_b)

    # Draw one shared set of samples so every summary is consistent.
    samples_a = test.sample("A", n=200_000, random_state=0)
    samples_b = test.sample("B", n=200_000, random_state=1)

    result = decide(test, loss_threshold=0.005, n_samples=200_000, random_state=7)
    ci_a = hdi(samples_a, credibility=0.95)
    ci_b = hdi(samples_b, credibility=0.95)

    print("=" * 64)
    print("Bayesian A/B test - quickstart")
    print("=" * 64)
    print(f"Variant A: {s_a:>6} / {n_a:>6}  (observed rate {s_a / n_a:.4f})")
    print(f"Variant B: {s_b:>6} / {n_b:>6}  (observed rate {s_b / n_b:.4f})")
    print()
    print(f"Posterior mean A:      {test.posterior_mean('A'):.4f}")
    print(f"Posterior mean B:      {test.posterior_mean('B'):.4f}")
    print(f"95% HDI A:             [{ci_a[0]:.4f}, {ci_a[1]:.4f}]")
    print(f"95% HDI B:             [{ci_b[0]:.4f}, {ci_b[1]:.4f}]")
    print()
    print(f"P(B > A):              {result['p_b_beats_a']:.4f}")
    print(f"Expected loss(A):      {result['expected_loss_a']:.5f}")
    print(f"Expected loss(B):      {result['expected_loss_b']:.5f}")
    ci_lo, ci_hi = result["credible_interval_diff"]
    print(f"95% CI of (B - A):     [{ci_lo:.4f}, {ci_hi:.4f}]")
    print()
    print(f"Decision:              {result['winner']}")
    print("=" * 64)

    # Plot to disk if matplotlib is available and we are running as a
    # script (not inside the test suite).
    try:
        import matplotlib

        matplotlib.use("Agg")
        figures_dir = Path(__file__).resolve().parent.parent / "figures"
        figures_dir.mkdir(exist_ok=True)
        out = figures_dir / "posteriors.png"
        ax = plot_posteriors(test, title="Posterior conversion rates")
        ax.figure.tight_layout()
        ax.figure.savefig(out, dpi=150)
        print(f"Saved posterior plot to {out}")
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"Skipping plot ({exc!s})")


if __name__ == "__main__":
    main()
