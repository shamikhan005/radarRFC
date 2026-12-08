from collections.abc import Iterator
from math import log2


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
