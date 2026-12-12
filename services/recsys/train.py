"""Train, evaluate and optionally promote the RadarRFC two-stage recommender."""

import argparse
import hashlib
import math
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from services.recsys.baselines import ItemCooccurrenceRecommender, PopularityRecommender
from services.recsys.features import FEATURE_NAMES
from services.recsys.metrics import evaluate_rankings
from services.recsys.ranker import TwoStageRecommender
from services.recsys.splits import temporal_train_val_test_split

BASELINES = (PopularityRecommender, ItemCooccurrenceRecommender)
HYBRID = "Stage-1 Hybrid"
FULL = "Full Two-Stage (Two-Tower + LightGBM)"


def evaluation_rankings(
    model: TwoStageRecommender,
    train: pd.DataFrame,
    users: set[str],
    *,
    include_baselines: bool = True,
) -> dict[str, dict[str, list[str]]]:
    """Rank the held-out users with the frozen model and train-only baselines."""
    predictions: dict[str, dict[str, list[str]]] = {}
    for baseline in BASELINES if include_baselines else ():
        fitted = baseline()
        fitted.fit(train)
        predictions[baseline.__name__] = {user: fitted.recommend(user, 100) for user in users}
    # The frozen model makes identical predictions for every user with no training history.
    predictions[HYBRID], predictions[FULL] = {}, {}
    cold: tuple[list[str], list[str]] | None = None
    for user in users:
        if user not in model.history and cold is not None:
            candidates, ranked = cold
        else:
            candidates = model.retrieve(user)
            ranked = []
            if candidates:
                x = model.features.transform(user, candidates)
                scores = np.asarray(model.booster.predict(x, num_threads=1))
                ranked = [candidates[i] for i in np.argsort(-scores, kind="stable")[:100]]
            if user not in model.history:
                cold = candidates, ranked
        predictions[HYBRID][user] = candidates[:100]
        predictions[FULL][user] = ranked
    return predictions


def evaluation_truth(window: pd.DataFrame) -> dict[str, set[str]]:
    return window.groupby("user_id")["repo_full_name"].agg(set).to_dict()


def evaluate(
    model: TwoStageRecommender, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> dict[str, dict[str, float]]:
    truths = {"val": evaluation_truth(val), "test": evaluation_truth(test)}
    predictions = evaluation_rankings(model, train, truths["val"].keys() | truths["test"].keys())
    comparison = {}
    for method, rankings in predictions.items():
        metrics = {}
        for split, truth in truths.items():
            values = evaluate_rankings(rankings, truth, (10, 50, 100))
            for key in ("ndcg_10", "recall_50", "recall_100", "mrr_10"):
                metrics[f"{split}_{key}"] = values[key]
        comparison[method] = metrics
    return comparison


def promote(
    model: TwoStageRecommender,
    champion: Path,
    experiment_id: str,
    digest: str,
    threshold: float | None,
) -> bool:
    keys = ("val_ndcg_10", "test_ndcg_10")
    if threshold is None:
        # Previous baseline CLI runs use the class name and input file digest.
        # Select one complete run by validation score, using test only to break ties.
        best = []
        client = mlflow.MlflowClient()
        for baseline in BASELINES:
            runs = client.search_runs(
                [experiment_id],
                max_results=1,
                filter_string=(
                    f"tags.`mlflow.runName` = '{baseline.__name__}' AND "
                    f"params.data_sha256 = '{digest}' AND attributes.status = 'FINISHED' "
                    "AND metrics.val_ndcg_10 >= 0 AND metrics.test_ndcg_10 >= 0"
                ),
                order_by=["metrics.val_ndcg_10 DESC", "metrics.test_ndcg_10 DESC"],
            )
            if runs:
                best.append(tuple(runs[0].data.metrics[key] for key in keys))
        target = max(best) if best else (math.inf, math.inf)
    else:
        if not math.isfinite(threshold):
            raise ValueError("Promotion threshold must be finite")
        target = (threshold, threshold)
    passed = all(
        model.offline_metrics[key] > floor for key, floor in zip(keys, target, strict=True)
    )
    if passed:
        model.save(champion)
    mlflow.set_tag("stage", "champion" if passed else "rejected")
    return passed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument(
        "--repos",
        type=Path,
        required=True,
        help="Metadata known by train_base end, or dated snapshots with a timestamp column",
    )
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--artifact-dir", type=Path, default=Path("data/artifacts/latest"))
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--min-ndcg-10", type=float)
    args = parser.parse_args(argv)
    artifact = args.artifact_dir.resolve()
    champion = artifact.parent / "champion"
    if artifact == champion:
        parser.error("The candidate artifact directory must differ from champion")
    with args.interactions.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        interactions = pd.read_parquet(source)
    repos = pd.read_parquet(args.repos)
    train, val, test = temporal_train_val_test_split(interactions)
    model = TwoStageRecommender()
    model.fit(train, val, repos)
    model.split_cutoffs.update(
        test_start=test.timestamp.min().isoformat(), test_end=test.timestamp.max().isoformat()
    )
    comparison = evaluate(model, train, val, test)
    model.offline_metrics = dict(comparison[FULL])
    for split in ("val", "test"):
        for k in (50, 100):
            model.offline_metrics[f"{split}_stage1_recall_{k}"] = comparison[HYBRID][
                f"{split}_recall_{k}"
            ]
    mlflow.set_tracking_uri(args.tracking_uri)
    exp = mlflow.set_experiment("radar-rfc-recsys")
    params = {"data_sha256": digest, "interactions": len(interactions), **model.split_cutoffs}
    for baseline in BASELINES:
        with mlflow.start_run(experiment_id=exp.experiment_id, run_name=baseline.__name__):
            mlflow.log_params(params)
            mlflow.log_metrics(comparison[baseline.__name__])
    with mlflow.start_run(experiment_id=exp.experiment_id, run_name=FULL):
        generation = model.save(artifact)
        mlflow.log_params(
            {
                **params,
                "retrieval_k": model.retrieval_k,
                "stage2_pool_size": model.stage2_pool_size,
                "seed": model.seed,
                "embedding_dim": model.features.tower.embedding_dim,
                "ranker_iterations": model.booster.current_iteration(),
                "artifact_path": str(generation),
                "model_version": model.model_version,
            }
        )
        mlflow.log_artifact(str(generation / "manifest.json"))
        mlflow.log_metrics(model.offline_metrics)
        mlflow.log_metrics(
            {
                f"importance_{name}": float(gain)
                for name, gain in zip(
                    FEATURE_NAMES, model.booster.feature_importance("gain"), strict=True
                )
            }
        )
        if args.promote:
            passed = promote(model, champion, exp.experiment_id, digest, args.min_ndcg_10)
            print("Promotion gate:", "champion" if passed else "rejected")
    print(pd.DataFrame.from_dict(comparison, orient="index").to_string(float_format="%.5f"))


if __name__ == "__main__":
    main()
