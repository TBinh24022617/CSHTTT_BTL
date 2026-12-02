"""
Statistical analysis utilities:
- Pairwise accuracy with BOTH tie-breaking rules:
  (1) Random tie-breaking with fixed seed (seed=42) as stated in Es et al. (2024) Section 5.
  (2) Half-credit tie scoring (tie = 0.5).
- Non-parametric Bootstrap 95% Confidence Intervals (B=2,000 resamples, seed=42).
- Pearson correlation r, p-value, MAE, exact-match rate.
- Paired Wilcoxon signed-rank test (two-sided & one-sided) for Block 2 RAG configurations.
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
from scipy import stats


def compute_pairwise_outcomes(
    high_scores: Sequence[float],
    low_scores: Sequence[float],
    seed: int = 42,
) -> dict[str, object]:
    """
    Compare scores assigned to human-preferred candidate (high_scores) vs inferior candidate (low_scores).
    """
    rng = np.random.default_rng(seed)
    n = len(high_scores)
    if n == 0:
        raise ValueError("Empty score arrays")

    wins = 0
    losses = 0
    ties = 0
    random_correct: list[float] = []
    half_correct: list[float] = []

    for h, l in zip(high_scores, low_scores):
        if np.isnan(h) or np.isnan(l):
            ties += 1
            random_correct.append(float(rng.integers(0, 2)))
            half_correct.append(0.5)
        elif h > l + 1e-9:
            wins += 1
            random_correct.append(1.0)
            half_correct.append(1.0)
        elif l > h + 1e-9:
            losses += 1
            random_correct.append(0.0)
            half_correct.append(0.0)
        else:
            ties += 1
            random_correct.append(float(rng.integers(0, 2)))
            half_correct.append(0.5)

    rand_arr = np.asarray(random_correct, dtype=np.float64)
    half_arr = np.asarray(half_correct, dtype=np.float64)

    rand_ci_low, rand_ci_high = bootstrap_ci(rand_arr, n_boot=2000, seed=seed)
    half_ci_low, half_ci_high = bootstrap_ci(half_arr, n_boot=2000, seed=seed)

    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "tie_rate": float(ties / n),
        "acc_random_tie": float(np.mean(rand_arr)),
        "acc_random_ci95": [rand_ci_low, rand_ci_high],
        "acc_half_tie": float(np.mean(half_arr)),
        "acc_half_ci95": [half_ci_low, half_ci_high],
    }


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def consistency_metrics(run1: Sequence[float], run2: Sequence[float]) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, MAE, RMSE, and exact-match rate between 2 runs."""
    a = np.asarray(run1, dtype=np.float64)
    b = np.asarray(run2, dtype=np.float64)
    mask = (~np.isnan(a)) & (~np.isnan(b))
    valid_n = int(np.sum(mask))
    if valid_n < 2:
        return {
            "valid_n": valid_n,
            "pearson_r": 0.0,
            "pearson_p": 1.0,
            "spearman_rho": 0.0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "exact_match_rate": 0.0,
            "within_005_rate": 0.0,
        }
    av = a[mask]
    bv = b[mask]
    if np.std(av) < 1e-12 or np.std(bv) < 1e-12:
        r_val, p_val = (1.0, 0.0) if np.allclose(av, bv) else (0.0, 1.0)
        rho_val = r_val
    else:
        r_res = stats.pearsonr(av, bv)
        r_val, p_val = float(r_res.statistic), float(r_res.pvalue)
        s_res = stats.spearmanr(av, bv)
        rho_val = float(s_res.statistic)

    diffs = np.abs(av - bv)
    return {
        "valid_n": valid_n,
        "pearson_r": r_val,
        "pearson_p": p_val,
        "spearman_rho": rho_val,
        "mae": float(np.mean(diffs)),
        "rmse": float(np.sqrt(np.mean(diffs ** 2))),
        "exact_match_rate": float(np.mean(diffs < 1e-6)),
        "within_005_rate": float(np.mean(diffs <= 0.05 + 1e-9)),
    }


def paired_wilcoxon_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict[str, float]:
    """
    Paired Wilcoxon signed-rank test between configuration A and configuration B.
    Handles exact ties cleanly via zero_method='wilcox'.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    mask = (~np.isnan(a)) & (~np.isnan(b))
    av, bv = a[mask], b[mask]
    diffs = bv - av
    non_zero = int(np.sum(np.abs(diffs) > 1e-9))
    mean_a = float(np.mean(av)) if len(av) else 0.0
    mean_b = float(np.mean(bv)) if len(bv) else 0.0
    median_a = float(np.median(av)) if len(av) else 0.0
    median_b = float(np.median(bv)) if len(bv) else 0.0
    ci_a = bootstrap_ci(av)
    ci_b = bootstrap_ci(bv)

    if non_zero == 0:
        stat_val, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(av, bv, zero_method="wilcox", alternative="two-sided")
        stat_val, p_val = float(res.statistic), float(res.pvalue)

    return {
        "n_pairs": int(len(av)),
        "n_nonzero_diffs": non_zero,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta_b_minus_a": float(mean_b - mean_a),
        "median_a": median_a,
        "median_b": median_b,
        "ci95_a": [ci_a[0], ci_a[1]],
        "ci95_b": [ci_b[0], ci_b[1]],
        "statistic": stat_val,
        "p_value": p_val,
        "significant_005": bool(p_val < 0.05),
    }
