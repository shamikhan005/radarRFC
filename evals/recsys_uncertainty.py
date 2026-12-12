"""Measure held-out user uncertainty and training stability on the temporal split."""

import argparse
from pathlib import Path
from statistics import fmean, stdev

import pandas as pd

from services.recsys.metrics import ndcg_at_k, paired_bootstrap, recall_at_k
from services.recsys.ranker import TwoStageRecommender
from services.recsys.splits import temporal_train_val_test_split
from services.recsys.train import BASELINES, FULL, evaluation_rankings, evaluation_truth

SEEDS = (42, 43, 44)
BOOTSTRAP_SEED = 42
N_RESAMPLES = 1000


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--repos", type=Path, required=True)
    args = parser.parse_args(argv)
    train, val, test = temporal_train_val_test_split(pd.read_parquet(args.interactions))
    repos = pd.read_parquet(args.repos)
    validation = evaluation_truth(val)
    held_out = evaluation_truth(test)
    users = validation.keys() | held_out.keys()
    test_metrics = (("Test NDCG@10", ndcg_at_k, 10), ("Test Recall@50", recall_at_k, 50))
    stability: dict[str, list[float]] = {
        "Val NDCG@10": [],
        "Test NDCG@10": [],
        "Test Recall@50": [],
    }
    print(f"Full Two-Stage minus baseline | model seed {SEEDS[0]} | {len(held_out)} test users")
    print(
        f"Paired user bootstrap | {N_RESAMPLES} resamples | seed {BOOTSTRAP_SEED} | "
        "two-sided centered p-values"
    )
    for seed in SEEDS:
        model = TwoStageRecommender(seed=seed)
        model.fit(train, val, repos)
        compare = seed == SEEDS[0]
        rankings = evaluation_rankings(model, train, users, include_baselines=compare)
        full = rankings[FULL]
        stability["Val NDCG@10"].append(
            fmean(ndcg_at_k(full[u], items, 10) for u, items in validation.items())
        )
        for name, metric, k in test_metrics:
            scores = {u: metric(full[u], items, k) for u, items in held_out.items()}
            stability[name].append(fmean(scores.values()))
            if not compare:
                continue
            for baseline in BASELINES:
                predictions = rankings[baseline.__name__]
                reference = {u: metric(predictions[u], items, k) for u, items in held_out.items()}
                result = paired_bootstrap(
                    scores, reference, n_resamples=N_RESAMPLES, seed=BOOTSTRAP_SEED
                )
                print(
                    f"{baseline.__name__} | {name} | delta {result.delta:+.6f} | "
                    f"95% CI [{result.ci_low:+.6f}, {result.ci_high:+.6f}] | "
                    f"p={result.p_value:.6f}"
                )

    print("Full Two-Stage | seeds " + ", ".join(map(str, SEEDS)) + " | mean ± sample std")
    for name, values in stability.items():
        print(
            f"{name} | "
            + ", ".join(f"{x:.6f}" for x in values)
            + f" | {fmean(values):.6f} ± {stdev(values):.6f}"
        )


if __name__ == "__main__":
    main()
