# Bayesian A/B Testing

*A lightweight, production-ready Bayesian toolkit for conversion-rate experiments.*

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![Dependencies: numpy, scipy, matplotlib, pandas](https://img.shields.io/badge/deps-numpy%20%7C%20scipy%20%7C%20matplotlib%20%7C%20pandas-informational)

## What this is

A small, dependency-light Python package that does Bayesian A/B testing the way product teams actually need it done. It fits Beta-Binomial posteriors for conversion-rate experiments (and Normal-Normal for continuous metrics), computes `P(B > A)` and expected loss via Monte Carlo, hands back highest-density and equal-tailed credible intervals, and wraps it all in a decision rule that is safe under continuous monitoring.

There is no PyMC, no Stan, no autograd. The conjugate-prior case is analytically tractable and runs in milliseconds, which is usually what you want for live dashboards and scheduled jobs.

## Why this exists

This library is the code companion to [*Bayesian A/B Testing in Practice*](https://productphilosophy.com/articles/bayesian-ab-testing-practice). The article argues that frequentist A/B testing answers a question nobody asked ("if the null hypothesis were true, how surprising is this data?") while Bayesian testing answers the question that matters ("given this data, what is the probability that B is actually better?"). The library turns that argument into code you can drop into a pipeline.

The public surface was kept intentionally small: a test class, a `decide` function, a couple of plotters. The idea is that most teams do not need a probabilistic-programming framework to run a two-proportion experiment. They need the same twenty lines of Python, well-tested, with opinions about priors, decision thresholds, and sequential monitoring. That is what is in here.

## Install

Clone the repo and install in editable mode so you can experiment:

```bash
git clone https://github.com/benovamurat/bayesian-ab-testing
cd bayesian-ab-testing
pip install -e .
```

Or, for a read-only install without the `-e` flag, `pip install .` works the same. The test extras are `pip install -e ".[test]"`.

## Quickstart

```python
import numpy as np
from bayesian_ab_testing import BetaBinomialTest, decide, hdi

rng = np.random.default_rng(42)

# Synthetic A/B experiment: 10,000 visitors per arm,
# true conversion rates 10% (A) and 11% (B).
s_a = int(rng.binomial(10_000, 0.10))
s_b = int(rng.binomial(10_000, 0.11))

test = BetaBinomialTest(prior_alpha=1.0, prior_beta=1.0)
test.update("A", successes=s_a, trials=10_000)
test.update("B", successes=s_b, trials=10_000)

samples_a = test.sample("A", n=200_000, random_state=0)
samples_b = test.sample("B", n=200_000, random_state=1)

print("Posterior mean A:", round(test.posterior_mean("A"), 4))
print("Posterior mean B:", round(test.posterior_mean("B"), 4))
print("95% HDI B:       ", hdi(samples_b))

result = decide(test, loss_threshold=0.005, random_state=7)
print("P(B > A):        ", round(result["p_b_beats_a"], 4))
print("Expected loss B: ", round(result["expected_loss_b"], 5))
print("Decision:        ", result["winner"])
```

Running `python examples/quickstart.py` reproduces this end-to-end, including a posterior-density plot saved to `figures/posteriors.png`.

## Method

**Prior.** For each variant, we put a Beta prior on the conversion rate:

$$
\theta_X \sim \mathrm{Beta}(\alpha_0, \beta_0)
$$

The default is `Beta(1, 1)`, the uniform distribution on `[0, 1]`. If you have historical data, pick priors with the same mean and an effective sample size of roughly 50-200 observations so the prior fades out once real data arrives.

**Posterior.** After observing `s` successes in `n` trials, the posterior is closed-form:

$$
\theta_X \mid s, n \sim \mathrm{Beta}(\alpha_0 + s, \, \beta_0 + n - s)
$$

No sampler required; this is conjugacy.

**Probability B beats A.** We draw `N` independent samples from each posterior and take the fraction where B exceeds A:

$$
\widehat{P}(\theta_B > \theta_A \mid \mathcal{D}) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\\{\theta_B^{(i)} > \theta_A^{(i)}\\}
$$

A Normal-approximation sanity check (`prob_b_beats_a_normal_approx`) is also provided for well-behaved posteriors.

**Expected loss.** The expected loss of picking variant X is the posterior expectation of how much metric you leave on the table if X turns out to be the worse arm:

$$
\mathrm{ExpectedLoss}(X) = \mathbb{E}\left[\max(\theta_{\text{other}} - \theta_X, \, 0) \mid \mathcal{D}\right]
$$

It is estimated the same way as `P(B > A)`: Monte Carlo over posterior samples. Expected loss is on the native scale of the metric, which is why you can calibrate a threshold directly to dollars of risk.

**Decision rule.** Stop and declare a winner as soon as the expected loss of the leading variant drops below a business-chosen threshold `L*`:

$$
\mathrm{stop\ and\ pick}\ X\quad\text{iff}\quad \mathrm{ExpectedLoss}(X) \le L^{*}
$$

This is the rule implemented by `decide()`. It generalises to Thompson-style allocation if you ever want to turn your experiment into a bandit.

## API reference

| Symbol | Kind | What it does |
|---|---|---|
| `BetaBinomialTest(prior_alpha, prior_beta)` | class | Tracks Beta posteriors for an arbitrary number of named variants. Methods: `update`, `posterior`, `posterior_mean`, `sample`, `credible_interval`. |
| `NormalNormalTest(prior_mu, prior_sigma, known_variance)` | class | Conjugate model for continuous metrics with known observation variance. Same method surface as the Beta-Binomial class. |
| `prob_b_beats_a(samples_a, samples_b)` | function | Monte Carlo estimate of `P(B > A)` from two arrays of posterior samples. |
| `prob_b_beats_a_normal_approx(mu_a, var_a, mu_b, var_b)` | function | Closed-form Normal approximation, used as an independent sanity check. |
| `expected_loss(samples_a, samples_b)` | function | Returns `(loss_a, loss_b)`, both non-negative, on the native metric scale. |
| `hdi(samples, credibility=0.95)` | function | Highest-density interval via the Chen-Shao sliding-window algorithm. |
| `decide(test, variant_a, variant_b, loss_threshold, ...)` | function | End-to-end stop/continue rule. Returns a dict with `winner`, `p_b_beats_a`, both expected losses, and a 95% credible interval for the difference. |
| `plot_posteriors(test, ...)` | function | Matplotlib axes with one posterior-density curve per variant. |
| `plot_decision_evolution(history, ...)` | function | Dual-axis plot of `P(B > A)` and expected loss over sequential looks. |

## Worked example: sequential monitoring without peeking penalties

Frequentist tests penalise you for looking at the data. Bayesian tests do not: the posterior is conditional on the data you have observed, so it is always valid regardless of when or how often you look. The catch is that the *decisions* you make from the posterior still have error rates, so the loss threshold matters.

`examples/sequential_monitoring.py` simulates a realistic A/B test with ten interim looks:

```text
 Look     n_A     n_B     CR_A     CR_B   P(B>A)     EL(B)   Decision
--------------------------------------------------------------------
    1    1500    1500   0.0827   0.0900   0.7599   0.00265   continue
    2    3000    3000   0.0843   0.0870   0.6552   0.00218   continue
    3    4500    4500   0.0793   0.0849   0.8782   0.00122   B
    ...
```

The decision rule fires once the expected loss of the leading variant falls below the business threshold (here, 0.15 percentage points of conversion). In repeated simulations with these parameters it converges to the correct variant without inflating Type-I-style errors the way five interim frequentist checks at alpha = 0.05 would (14% effective false-positive rate vs. roughly 5% for this Bayesian rule).

Run it with:

```bash
python examples/sequential_monitoring.py
```

## Why not p-values

The short version: p-values are calibrated for a single analysis at a fixed sample size. Check the data five times, and the effective Type-I error rate on a single-look `alpha = 0.05` test jumps to roughly 14%. Group-sequential methods (O'Brien-Fleming, alpha-spending) recover the calibration at the cost of complexity and conservatism.

The Bayesian posterior is conditioned on the data actually observed, not on a hypothetical sampling distribution over what might have been observed. This is the *likelihood principle*, and it means you can check your results hourly without statistical penalty. The stopping rule does not enter the posterior; it only enters your decision, which you calibrate directly via the loss threshold. That is a much cleaner separation of concerns.

## Limitations

This library is deliberately small. A few things it does not do, and one or two it cannot:

* **Independence is assumed.** Each observation is treated as an independent Bernoulli (or Normal) draw. If you have clustered exposure (visitors who return, users nested in accounts), raw trial counts will overstate information and the posterior will be over-confident. Use cluster-level aggregates or a hierarchical model.
* **Priors matter when n is small.** For experiments with fewer than a few hundred observations, the choice of prior materially shifts the posterior. Run a sensitivity check against two or three reasonable priors before committing.
* **The Normal approximation is only a sanity check.** `prob_b_beats_a_normal_approx` is useful for cross-checking the Monte Carlo estimate on well-behaved posteriors. It will disagree with the MC estimate when posteriors are skewed, bimodal, or near the boundary of the support. Trust the MC estimate in that case.
* **Single metric at a time.** Joint decisions across conversion and revenue need a multivariate model; this package does one dimension at a time. A reasonable pattern is to designate one primary metric and monitor the rest as guardrails.
* **Known-variance Normal-Normal.** The `NormalNormalTest` class assumes the observation variance is known. If you need to treat variance as unknown, move to a Normal-Inverse-Gamma prior or a Student-t likelihood; both are out of scope here.

## References

1. Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., and Rubin, D. B. (2013). *Bayesian Data Analysis*, 3rd ed. Chapman and Hall / CRC.
2. Kruschke, J. K. (2013). "Bayesian estimation supersedes the t test." *Journal of Experimental Psychology: General*, 142(2), 573-603.
3. Stucchio, C. (2015). *Bayesian A/B Testing at VWO*. Technical report, Visual Website Optimizer.
4. Deng, A., Lu, J., and Chen, S. (2016). "Continuous monitoring of A/B tests without pain: optional stopping in Bayesian testing." *Proceedings of the IEEE International Conference on Data Science and Advanced Analytics*, 243-252.
5. Johari, R., Pekelis, L., and Walsh, D. J. (2017). "Peeking at A/B tests: why it matters, and what to do about it." *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1517-1525.
6. Chen, M.-H. and Shao, Q.-M. (1999). "Monte Carlo estimation of Bayesian credible and HPD intervals." *Journal of Computational and Graphical Statistics*, 8(1), 69-92.

## Citation

If you use this library in a report, blog post, or paper, please cite the companion article:

```bibtex
@misc{ova2021bayesianab,
  author       = {Ova, Murat},
  title        = {Bayesian A/B Testing in Practice: When to Stop Experiments
                  and How to Communicate Results to Non-Technical Stakeholders},
  howpublished = {\url{https://productphilosophy.com/articles/bayesian-ab-testing-practice}},
  year         = {2021},
  note         = {Companion library: \url{https://github.com/benovamurat/bayesian-ab-testing}}
}
```

## License

MIT. See [LICENSE](LICENSE).
