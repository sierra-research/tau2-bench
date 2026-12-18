"""Confidence intervals and paired comparisons over per-task metric values.

The task is the sampling unit. Trials of the same task are correlated, so the
statistics below work on one value per task (for example the task's mean
reward or its unbiased pass^k estimate) and treat the tasks as a sample from
the population of tasks the benchmark stands for. The interval therefore
covers both the trial-to-trial noise and the choice of tasks.

Two methods are available:

- ``"bootstrap"``: percentile bootstrap over tasks.
- ``"normal"``: CLT interval, mean +/- z * sd / sqrt(n_tasks).

Paired comparisons use the per-task differences on the tasks both runs share,
which removes the task-difficulty variance that both runs have in common.
"""

import itertools
from statistics import NormalDist
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel

CIMethod = Literal["bootstrap", "normal"]

# Up to this many non-zero per-task differences, the paired sign-flip test
# enumerates all 2**n sign patterns instead of sampling them.
MAX_EXACT_SIGN_FLIP_TASKS = 16


class ConfidenceInterval(BaseModel):
    """A point estimate with a confidence interval."""

    estimate: float
    lower: float
    upper: float
    std_error: float
    confidence_level: float
    method: CIMethod
    num_tasks: int


class PairedComparison(BaseModel):
    """Difference (a - b) between two runs on the tasks they share."""

    estimate_a: float
    estimate_b: float
    difference: ConfidenceInterval
    p_value: float
    num_tasks: int


def _check_inputs(values: np.ndarray, confidence_level: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("Expected one value per task.")
    if len(values) < 2:
        raise ValueError("At least two tasks are needed for a confidence interval.")
    if np.isnan(values).any():
        raise ValueError("Per-task values must not contain NaN.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")
    return values


def _interval(
    values: np.ndarray,
    resampled_means: Optional[np.ndarray],
    confidence_level: float,
    method: CIMethod,
) -> ConfidenceInterval:
    estimate = float(values.mean())
    alpha = 1 - confidence_level
    if method == "normal":
        std_error = float(values.std(ddof=1) / np.sqrt(len(values)))
        z = NormalDist().inv_cdf(1 - alpha / 2)
        lower, upper = estimate - z * std_error, estimate + z * std_error
    elif method == "bootstrap":
        std_error = float(resampled_means.std(ddof=1))
        lower, upper = np.quantile(resampled_means, [alpha / 2, 1 - alpha / 2])
    else:
        raise ValueError(f"Unknown method {method!r}; use 'bootstrap' or 'normal'.")
    return ConfidenceInterval(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        std_error=std_error,
        confidence_level=confidence_level,
        method=method,
        num_tasks=len(values),
    )


def _bootstrap_indices(
    num_tasks: int, n_resamples: int, seed: Optional[int]
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, num_tasks, size=(n_resamples, num_tasks))


def mean_confidence_interval(
    values: np.ndarray,
    confidence_level: float = 0.95,
    method: CIMethod = "bootstrap",
    n_resamples: int = 10_000,
    seed: Optional[int] = 0,
) -> ConfidenceInterval:
    """
    Confidence interval for the mean of per-task values.

    Args:
        values: One value per task, e.g. the per-task pass^k estimates.
        confidence_level: Coverage of the interval, e.g. 0.95.
        method: "bootstrap" (percentile bootstrap over tasks) or "normal".
        n_resamples: Bootstrap resamples (ignored for "normal").
        seed: Seed for the bootstrap resampling.
    """
    values = _check_inputs(values, confidence_level)
    resampled_means = None
    if method == "bootstrap":
        idx = _bootstrap_indices(len(values), n_resamples, seed)
        resampled_means = values[idx].mean(axis=1)
    return _interval(values, resampled_means, confidence_level, method)


def sign_flip_p_value(
    differences: np.ndarray,
    n_resamples: int = 10_000,
    seed: Optional[int] = 0,
) -> float:
    """
    Two-sided paired randomization (sign-flip) test of a zero mean difference.

    Under the null hypothesis the two runs are exchangeable within each task,
    so every per-task difference is equally likely to have either sign. The
    test is exact when there are at most ``MAX_EXACT_SIGN_FLIP_TASKS``
    non-zero differences, and Monte Carlo otherwise.
    """
    differences = np.asarray(differences, dtype=float)
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 1.0
    observed = abs(nonzero.sum())
    # Small tolerance so that ties with the observed statistic count.
    tolerance = 1e-9 * max(1.0, observed)
    if len(nonzero) <= MAX_EXACT_SIGN_FLIP_TASKS:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(nonzero))))
        stats = np.abs(signs @ nonzero)
        return float(np.mean(stats >= observed - tolerance))
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_resamples, len(nonzero)))
    stats = np.abs(signs @ nonzero)
    return float((1 + np.sum(stats >= observed - tolerance)) / (1 + n_resamples))


def paired_comparison(
    values_a: np.ndarray,
    values_b: np.ndarray,
    confidence_level: float = 0.95,
    method: CIMethod = "bootstrap",
    n_resamples: int = 10_000,
    seed: Optional[int] = 0,
) -> PairedComparison:
    """
    Compare two runs on the same tasks (values aligned by task).

    The interval is for mean(a) - mean(b). The p-value is from the paired
    sign-flip test and does not depend on ``method``.
    """
    values_a = _check_inputs(values_a, confidence_level)
    values_b = _check_inputs(values_b, confidence_level)
    if values_a.shape != values_b.shape:
        raise ValueError("Both runs need one value for each shared task.")
    differences = values_a - values_b
    resampled_means = None
    if method == "bootstrap":
        idx = _bootstrap_indices(len(differences), n_resamples, seed)
        resampled_means = differences[idx].mean(axis=1)
    return PairedComparison(
        estimate_a=float(values_a.mean()),
        estimate_b=float(values_b.mean()),
        difference=_interval(differences, resampled_means, confidence_level, method),
        p_value=sign_flip_p_value(differences, n_resamples=n_resamples, seed=seed),
        num_tasks=len(differences),
    )
