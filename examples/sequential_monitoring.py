"""Sequential monitoring demo: ten interim looks on the same experiment.

Run me directly:

::

    python examples/sequential_monitoring.py

The script simulates a running A/B test and performs ten interim analyses
at evenly-spaced sample sizes. At each look, it updates the posterior with
the new batch, re-computes P(B > A), expected loss, and the recommended
action. It prints a compact history table and optionally saves a figure to
``figures/sequential_decision.png``.

The point of the demo is to show that the Bayesian decision rule can be
checked at every look without inflating the error rate the way repeated
frequentist p-value checks do. The stopping decision is driven by expected
loss (business-scale risk), not by an alpha threshold that depends on the
shape of the sampling distribution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bayesian_ab_testing import BetaBinomialTest, decide, plot_decision_evolution
from bayesian_ab_testing.decision import DecisionSnapshot


def main() -> None:
    rng = np.random.default_rng(seed=20260420)

    # Ground truth: a modest 0.6pp absolute lift.
    cr_a_true = 0.080
    cr_b_true = 0.086

    # Ten interim looks of 1500 visitors per arm per look.
    per_look = 1_500
    n_looks = 10
    loss_threshold = 0.0015  # 0.15 percentage points of conversion risk

    test = BetaBinomialTest(prior_alpha=1.0, prior_beta=1.0)

    history: list[DecisionSnapshot] = []
    totals = {"A": 0, "B": 0}

    print("=" * 84)
    print(
        f"{'Look':>4}  {'n_A':>6}  {'n_B':>6}  {'CR_A':>7}  {'CR_B':>7}  "
        f"{'P(B>A)':>7}  {'EL(B)':>8}  {'Decision':>10}"
    )
    print("-" * 84)

    for step in range(1, n_looks + 1):
        s_a = int(rng.binomial(per_look, cr_a_true))
        s_b = int(rng.binomial(per_look, cr_b_true))
        test.update("A", successes=s_a, trials=per_look)
        test.update("B", successes=s_b, trials=per_look)
        totals["A"] += per_look
        totals["B"] += per_look

        result = decide(
            test,
            loss_threshold=loss_threshold,
            n_samples=100_000,
            random_state=step,
        )

        snap = DecisionSnapshot(
            step=step,
            total_a=totals["A"],
            total_b=totals["B"],
            p_b_beats_a=result["p_b_beats_a"],
            expected_loss_a=result["expected_loss_a"],
            expected_loss_b=result["expected_loss_b"],
            winner=result["winner"],
        )
        history.append(snap)

        print(
            f"{step:>4}  {totals['A']:>6}  {totals['B']:>6}  "
            f"{test.posterior_mean('A'):>7.4f}  {test.posterior_mean('B'):>7.4f}  "
            f"{snap.p_b_beats_a:>7.4f}  {snap.expected_loss_b:>8.5f}  "
            f"{snap.winner:>10}"
        )

    print("=" * 84)
    stopped_at = next((h.step for h in history if h.winner != "continue"), None)
    if stopped_at is not None:
        print(f"Decision rule first fires at interim look {stopped_at}.")
    else:
        print("Decision rule did not fire within the planned horizon.")

    try:
        import matplotlib

        matplotlib.use("Agg")
        figures_dir = Path(__file__).resolve().parent.parent / "figures"
        figures_dir.mkdir(exist_ok=True)
        out = figures_dir / "sequential_decision.png"
        ax = plot_decision_evolution(history, loss_threshold=loss_threshold)
        ax.figure.tight_layout()
        ax.figure.savefig(out, dpi=150)
        print(f"Saved decision-evolution plot to {out}")
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"Skipping plot ({exc!s})")


if __name__ == "__main__":
    main()
