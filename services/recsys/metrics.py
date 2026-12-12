from collections.abc import Iterator, Mapping
from math import log2
from typing import NamedTuple

import numpy as np


class BootstrapResult(NamedTuple):
    delta: float
    ci_low: float
    ci_high: float
    p_value: float


def paired_bootstrap(
    scores: Mapping[str, float],
    baseline: Mapping[str, float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> BootstrapResult:
    """Bootstrap the macro-mean difference over matched users, including zero scores.

    Use raw resampled deltas for the percentile interval. For the two-sided
    null test, center them at zero and count absolute deviations at least as
    large as the observed effect, with a plus-one Monte Carlo correction.
    """
    if not scores or scores.keys() != baseline.keys():
        raise ValueError("Both models must score the same nonempty set of users")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    differences = np.array([scores[u] - baseline[u] for u in sorted(scores)], dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("Paired differences must be finite")
    delta = float(differences.mean())
    rng = np.random.default_rng(seed)
    # Draw one replicate at a time to keep memory linear in the number of users.
    draws = np.empty(n_resamples)
    for i in range(n_resamples):
        draws[i] = rng.choice(differences, size=len(differences), replace=True).mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    extreme = np.count_nonzero(np.abs(draws - delta) >= abs(delta))
    return BootstrapResult(delta, float(low), float(high), (extreme + 1) / (n_resamples + 1))


def _hit_ranks(recommended: list[str], ground_truth: set[str], k: int) -> Iterator[int]:
    seen: set[str] = set()
    for rank, item in enumerate(recommended[: max(k, 0)], start=1):
        if item in ground_truth and item not in seen:
            seen.add(item)
            yield rank


def recall_at_k(recommended: list[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    return sum(1 for _ in _hit_ranks(recommended, ground_truth, k)) / len(ground_truth)


def ndcg_at_k(recommended: list[str], ground_truth: set[str], k: int) -> float:
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(ground_truth)) + 1))
    if not ideal:
        return 0.0
    return sum(1 / log2(rank + 1) for rank in _hit_ranks(recommended, ground_truth, k)) / ideal


def mrr_at_k(recommended: list[str], ground_truth: set[str], k: int) -> float:
    rank = next(_hit_ranks(recommended, ground_truth, k), None)
    return 1 / rank if rank else 0.0


def evaluate_rankings(
    predictions: dict[str, list[str]],
    ground_truth: dict[str, set[str]],
    ks: tuple[int, ...] = (10, 50),
) -> dict[str, float]:
    """Macro-average over labeled users, including those with no predictions."""
    users = [user for user, truth in ground_truth.items() if truth]
    metrics = {"recall": recall_at_k, "ndcg": ndcg_at_k, "mrr": mrr_at_k}
    return {
        f"{name}_{k}": sum(
            metric(predictions.get(user, []), ground_truth[user], k) for user in users
        )
        / max(1, len(users))
        for k in ks
        for name, metric in metrics.items()
    }
