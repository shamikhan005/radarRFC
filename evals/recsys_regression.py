"""Evaluate the temporal validation and test windows of a real interaction sample."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from services.ingestion.schemas import InteractionSchema, RepoMetadataSchema
from services.recsys.baselines import ItemCooccurrenceRecommender, PopularityRecommender
from services.recsys.ranker import TwoStageRecommender
from services.recsys.splits import temporal_train_val_test_split
from services.recsys.train import FULL, evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--repos", type=Path, required=True)
    parser.add_argument("--min-val-ndcg", type=float, default=0.01)
    parser.add_argument("--min-test-ndcg", type=float, default=0.01)
    args = parser.parse_args(argv)
    events = InteractionSchema.validate(pd.read_parquet(args.interactions))
    repos = RepoMetadataSchema.validate(pd.read_parquet(args.repos))
    train, val, test = temporal_train_val_test_split(events)
    model = TwoStageRecommender()
    model.fit(train, val, repos)
    results = evaluate(model, train, val, test)
    print("| Model | val_ndcg_10 | test_ndcg_10 |")
    print("| --- | ---: | ---: |")
    for method in (PopularityRecommender.__name__, ItemCooccurrenceRecommender.__name__, FULL):
        scores = results[method]
        label = TwoStageRecommender.__name__ if method == FULL else method
        print(f"| {label} | {scores['val_ndcg_10']:.6f} | {scores['test_ndcg_10']:.6f} |")
    passed = (
        results[FULL]["val_ndcg_10"] >= args.min_val_ndcg
        and results[FULL]["test_ndcg_10"] >= args.min_test_ndcg
        and results[FULL]["test_ndcg_10"] > results[PopularityRecommender.__name__]["test_ndcg_10"]
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
