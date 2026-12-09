"""Evaluate training-window recommenders on future GH Archive interactions."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from scipy import sparse

from services.recsys.metrics import evaluate_rankings
from services.recsys.splits import temporal_train_val_test_split


class PopularityRecommender:
    def fit(self, train_df: pd.DataFrame) -> None:
        if train_df.empty or train_df[["user_id", "repo_full_name"]].isna().any().any():
            raise ValueError("Training requires interactions with user and repository identifiers")
        counts = train_df.groupby("repo_full_name", sort=True).size()
        # The stable sort breaks equal counts by repository name.
        self.popularity: list[str] = counts.sort_values(
            ascending=False, kind="stable"
        ).index.tolist()
        self.history: dict[str, set[str]] = (
            train_df.groupby("user_id")["repo_full_name"].agg(set).to_dict()
        )

    def recommend(self, user_id: str, k: int) -> list[str]:
        seen = self.history.get(user_id, set())
        return list(islice((repo for repo in self.popularity if repo not in seen), max(k, 0)))


class ItemCooccurrenceRecommender(PopularityRecommender):
    def fit(self, train_df: pd.DataFrame) -> None:
        super().fit(train_df)
        edges = train_df[["user_id", "repo_full_name"]].drop_duplicates()
        rows, users = pd.factorize(edges["user_id"], sort=True)
        cols, repos = pd.factorize(edges["repo_full_name"], sort=True)
        self.repos: list[str] = repos.tolist()
        self.user_rows = {user: row for row, user in enumerate(users)}
        self.matrix = sparse.csr_matrix(
            (np.ones(len(edges)), (rows, cols)), shape=(len(users), len(repos))
        )
        # For binary columns the squared L2 norm equals the distinct user count.
        frequencies = np.bincount(cols, minlength=len(repos))
        normalized = self.matrix @ sparse.diags(1 / np.sqrt(frequencies))
        self.similarity = (normalized.T @ normalized).tocsr()
        self.similarity.setdiag(0)
        self.similarity.eliminate_zeros()

    def scores(self, user_id: str) -> dict[str, float]:
        if user_id not in self.user_rows:
            return {}
        scores = self.matrix.getrow(self.user_rows[user_id]) @ self.similarity
        return {
            self.repos[col]: float(score)
            for col, score in zip(scores.indices, scores.data, strict=True)
        }

    def recommend(self, user_id: str, k: int) -> list[str]:
        if k <= 0 or user_id not in self.user_rows:
            return super().recommend(user_id, k)
        seen = self.history[user_id]
        candidates = [
            (score, repo) for repo, score in self.scores(user_id).items() if repo not in seen
        ]
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        ranked = [repo for _, repo in candidates[:k]]
        if len(ranked) < k:
            excluded = seen.union(ranked)
            remaining = (repo for repo in self.popularity if repo not in excluded)
            ranked.extend(islice(remaining, k - len(ranked)))
        return ranked


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="radar-rfc-recsys")
    args = parser.parse_args(argv)

    with args.interactions.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        interactions = pd.read_parquet(source)
    train, val, test = temporal_train_val_test_split(interactions)
    params: dict[str, str | int] = {
        "data_sha256": digest,
        "users": interactions["user_id"].nunique(),
        "repos": interactions["repo_full_name"].nunique(),
        "interactions": len(interactions),
    }
    for name, window in (("train", train), ("val", val), ("test", test)):
        params.update(
            {
                f"{name}_start": window["timestamp"].min().isoformat(),
                f"{name}_end": window["timestamp"].max().isoformat(),
                f"{name}_users": window["user_id"].nunique(),
                f"{name}_repos": window["repo_full_name"].nunique(),
                f"{name}_interactions": len(window),
            }
        )
    truths = {
        name: window.groupby("user_id")["repo_full_name"].agg(set).to_dict()
        for name, window in (("val", val), ("test", test))
    }

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment(args.experiment)
    comparison: dict[str, dict[str, float]] = {}
    for model in (PopularityRecommender(), ItemCooccurrenceRecommender()):
        model_name = type(model).__name__
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=model_name):
            mlflow.log_params(params)
            model.fit(train)
            metrics = {}
            for name, truth in truths.items():
                predictions = {user: model.recommend(user, 50) for user in truth}
                for metric, value in evaluate_rankings(predictions, truth).items():
                    metrics[f"{name}_{metric}"] = value
            mlflow.log_metrics(metrics)
            comparison[model_name] = metrics

    columns = [
        f"{name}_{metric}" for name in truths for metric in ("ndcg_10", "recall_50", "mrr_10")
    ]
    print(pd.DataFrame.from_dict(comparison, orient="index")[columns].to_string())


if __name__ == "__main__":
    main()
