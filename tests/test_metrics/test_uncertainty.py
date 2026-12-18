"""Task-level confidence intervals and paired comparisons for avg_reward / pass^k.

Reference values come from R 4.x and SciPy 1.17 on the same per-task values:

    a <- c(1, .75, .5, 0, 1, 1, .25, 0, .75, 1, .5, 0)
    b <- c(1, .5, .5, .25, .75, 1, 0, 0, .5, 1, .25, 0)
    mean(x) + c(-1, 1) * qnorm(0.975) * sd(x) / sqrt(length(x))  # normal
    boot.ci(boot(x, function(x, i) mean(x[i]), R = 200000), type = "perc")
    scipy.stats.bootstrap((x,), np.mean, method="percentile")
    scipy.stats.permutation_test((d,), np.mean, permutation_type="samples",
                                 n_resamples=np.inf)  # exact sign-flip test
"""

from math import comb
from pathlib import Path

import numpy as np
import pytest

from tau2.data_model.simulation import Results
from tau2.metrics.agent_metrics import (
    compare_results,
    compute_confidence_intervals,
    compute_metrics,
)
from tau2.metrics.uncertainty import (
    mean_confidence_interval,
    paired_comparison,
    sign_flip_p_value,
)

A = np.array([1, 0.75, 0.5, 0, 1, 1, 0.25, 0, 0.75, 1, 0.5, 0])
B = np.array([1, 0.5, 0.5, 0.25, 0.75, 1, 0, 0, 0.5, 1, 0.25, 0])

RESULTS_DIR = Path(__file__).parents[2] / "data" / "tau2" / "results" / "final"
CLAUDE_AIRLINE = (
    RESULTS_DIR
    / "claude-3-7-sonnet-20250219_airline_default_gpt-4.1-2025-04-14_4trials.json"
)
GPT41_AIRLINE = (
    RESULTS_DIR / "gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json"
)


def test_normal_interval_matches_r_and_scipy():
    ci = mean_confidence_interval(A, method="normal")
    assert ci.estimate == pytest.approx(0.5625)
    assert ci.lower == pytest.approx(0.3279346689, abs=1e-9)
    assert ci.upper == pytest.approx(0.7970653311, abs=1e-9)
    assert ci.std_error == pytest.approx(0.1196783885, abs=1e-9)
    assert ci.num_tasks == 12


def test_bootstrap_interval_matches_r_and_scipy_percentile():
    ci = mean_confidence_interval(A, method="bootstrap", n_resamples=200_000)
    # R boot.ci(type = "perc") and scipy percentile bootstrap: [0.3333, 0.7917]
    assert ci.lower == pytest.approx(1 / 3, abs=0.01)
    assert ci.upper == pytest.approx(0.7916667, abs=0.01)
    assert ci.method == "bootstrap"


def test_bootstrap_is_reproducible_with_seed():
    first = mean_confidence_interval(A, seed=7)
    second = mean_confidence_interval(A, seed=7)
    assert first == second


def test_paired_comparison_matches_r_and_scipy():
    normal = paired_comparison(A, B, method="normal")
    assert normal.estimate_a == pytest.approx(0.5625)
    assert normal.estimate_b == pytest.approx(0.4791667, abs=1e-7)
    assert normal.difference.estimate == pytest.approx(1 / 12)
    assert normal.difference.lower == pytest.approx(-0.0087973993, abs=1e-9)
    assert normal.difference.upper == pytest.approx(0.1754640659, abs=1e-9)
    # Exact sign-flip test over the 6 non-zero differences (R and scipy).
    assert normal.p_value == pytest.approx(0.21875, abs=1e-12)

    boot = paired_comparison(A, B, method="bootstrap", n_resamples=200_000)
    assert boot.difference.lower == pytest.approx(0.0, abs=0.01)
    assert boot.difference.upper == pytest.approx(1 / 6, abs=0.01)
    assert boot.p_value == normal.p_value


def test_sign_flip_monte_carlo_matches_exact_test():
    # 18 non-zero differences: above the exact-enumeration limit, so sampled.
    differences = np.tile(A - B, 3)
    p_value = sign_flip_p_value(differences, n_resamples=200_000)
    # scipy.stats.permutation_test(..., n_resamples=np.inf): 0.007537841796875
    assert p_value == pytest.approx(0.0075378418, abs=0.002)


def test_sign_flip_without_differences():
    assert sign_flip_p_value(np.zeros(5)) == 1.0


def test_needs_two_tasks():
    with pytest.raises(ValueError):
        mean_confidence_interval(np.array([1.0]))
    with pytest.raises(ValueError):
        paired_comparison(A, B[:-1])


@pytest.mark.parametrize("method", ["bootstrap", "normal"])
def test_coverage_of_pass_hat_k_intervals(method):
    # Tasks drawn with success probability p ~ Beta(0.5, 0.5), 4 trials each.
    # The population pass^k is E[p^k]; a 95% interval should cover it in
    # about 95% of simulated benchmarks.
    rng = np.random.default_rng(2026)
    reps, num_tasks, num_trials = 400, 50, 4
    covered = {1: 0, 4: 0}
    truth = {1: 0.5, 4: 0.5 * 1.5 * 2.5 * 3.5 / (1 * 2 * 3 * 4)}
    for rep in range(reps):
        successes = rng.binomial(num_trials, rng.beta(0.5, 0.5, num_tasks))
        for k in covered:
            values = np.array([comb(s, k) / comb(num_trials, k) for s in successes])
            ci = mean_confidence_interval(
                values, method=method, n_resamples=1_000, seed=rep
            )
            covered[k] += ci.lower <= truth[k] <= ci.upper
    for k in covered:
        assert 0.91 <= covered[k] / reps <= 0.99


def test_intervals_on_released_results_match_reported_metrics():
    results = Results.load(CLAUDE_AIRLINE)
    metrics = compute_metrics(results)
    assert metrics.confidence_intervals is None  # default output unchanged

    cis = compute_confidence_intervals(results)
    assert sorted(cis) == ["avg_reward", "pass^1", "pass^2", "pass^3", "pass^4"]
    assert cis["avg_reward"].estimate == pytest.approx(metrics.avg_reward)
    for k, value in metrics.pass_hat_ks.items():
        ci = cis[f"pass^{k}"]
        assert ci.estimate == pytest.approx(value)
        assert ci.lower < value < ci.upper
        assert ci.num_tasks == 50

    with_ci = compute_metrics(results, confidence_level=0.9, ci_method="normal")
    assert with_ci.confidence_intervals["pass^1"].confidence_level == 0.9
    assert "pass_hat_1_ci_lower" in with_ci.as_dict()


def test_compare_released_results_is_paired_by_task():
    claude = Results.load(CLAUDE_AIRLINE)
    gpt = Results.load(GPT41_AIRLINE)
    comparison = compare_results(claude, gpt)
    metrics_a, metrics_b = compute_metrics(claude), compute_metrics(gpt)
    pass1 = comparison["pass^1"]
    assert pass1.num_tasks == 50
    assert pass1.difference.estimate == pytest.approx(
        metrics_a.pass_hat_ks[1] - metrics_b.pass_hat_ks[1]
    )
    # Pairing removes the shared task variance: the interval on the
    # difference is narrower than combining the two separate intervals.
    unpaired_se = np.hypot(
        compute_confidence_intervals(claude)["pass^1"].std_error,
        compute_confidence_intervals(gpt)["pass^1"].std_error,
    )
    assert pass1.difference.std_error < unpaired_se
