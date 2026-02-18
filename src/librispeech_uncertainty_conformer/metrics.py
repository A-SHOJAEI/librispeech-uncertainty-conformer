from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np


def _levenshtein_stats(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int]:
    n = len(ref)
    m = len(hyp)

    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n + 1):
        dp[i, 0] = i
    for j in range(m + 1):
        dp[0, j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
            else:
                dp[i, j] = min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]) + 1

    return int(dp[n, m]), max(n, 1)


def word_error_stats(reference: str, hypothesis: str) -> Tuple[int, int]:
    ref_tokens = reference.strip().split()
    hyp_tokens = hypothesis.strip().split()
    return _levenshtein_stats(ref_tokens, hyp_tokens)


def char_error_stats(reference: str, hypothesis: str) -> Tuple[int, int]:
    ref_chars = list(reference.replace(" ", ""))
    hyp_chars = list(hypothesis.replace(" ", ""))
    return _levenshtein_stats(ref_chars, hyp_chars)


def safe_ratio(errors: int, total: int) -> float:
    return float(errors) / float(total if total > 0 else 1)


def bootstrap_delta_ci(
    baseline_errors: Iterable[int],
    baseline_totals: Iterable[int],
    experiment_errors: Iterable[int],
    experiment_totals: Iterable[int],
    n_samples: int,
    confidence: float,
    seed: int,
) -> dict[str, float]:
    base_e = np.asarray(list(baseline_errors), dtype=np.float64)
    base_t = np.asarray(list(baseline_totals), dtype=np.float64)
    exp_e = np.asarray(list(experiment_errors), dtype=np.float64)
    exp_t = np.asarray(list(experiment_totals), dtype=np.float64)

    if not (len(base_e) == len(base_t) == len(exp_e) == len(exp_t)):
        raise ValueError("Bootstrap inputs must have equal length.")

    if len(base_e) == 0:
        return {"delta": 0.0, "lower": 0.0, "upper": 0.0}

    rng = np.random.default_rng(seed)
    idx = np.arange(len(base_e))
    deltas = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        sample = rng.choice(idx, size=len(idx), replace=True)
        b = np.sum(base_e[sample]) / max(np.sum(base_t[sample]), 1.0)
        e = np.sum(exp_e[sample]) / max(np.sum(exp_t[sample]), 1.0)
        deltas[i] = e - b

    alpha = (1.0 - confidence) / 2.0
    return {
        "delta": float(np.mean(deltas)),
        "lower": float(np.quantile(deltas, alpha)),
        "upper": float(np.quantile(deltas, 1.0 - alpha)),
    }
