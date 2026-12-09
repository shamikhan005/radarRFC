import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch

from services.recsys.features import FEATURE_NAMES, FeatureBuilder
from services.recsys.ranker import TwoStageRecommender
from services.recsys.train import evaluate, main, promote
from services.recsys.two_tower import TwoTowerModel
from shared.schemas import FeatureAttribution


@pytest.fixture
def graph():
    # Distinct repositories in each cluster. At each later timestamp, users
    # discover neighbors already present elsewhere in the training catalog.
    rows = []
    for day in range(10):
        for cluster in ("audio", "image", "video"):
            for member in range(12):
                repo = f"{cluster}/item{(member + day) % 12}"
                rows.append(
                    (f"{cluster}{member}", repo, day, "ForkEvent" if day % 2 else "WatchEvent")
                )
    df = pd.DataFrame(rows, columns=["user_id", "repo_full_name", "timestamp", "event_type"])
    df["timestamp"] = pd.to_datetime(df.timestamp, unit="D", utc=True)
    repos = pd.DataFrame({"repo_full_name": sorted(df.repo_full_name.unique())})
    repos["description"] = repos.repo_full_name.str.split("/").str[0]
    repos["language"], repos["license"], repos["stars_count"] = "Python", "MIT", 3
    return df, repos


def test_tower_training_inference_and_checkpoint(graph, tmp_path):
    train = graph[0].iloc[:144]
    model = TwoTowerModel(embedding_dim=12)
    losses = model.fit(train, epochs=18, batch_size=144, lr=0.02)
    assert losses[-1] < losses[0]
    ids = torch.tensor([0, 1])
    users, items = model(ids, ids)
    torch.testing.assert_close(users.norm(dim=1), torch.ones(2))
    torch.testing.assert_close(items.norm(dim=1), torch.ones(2))
    other = TwoTowerModel(embedding_dim=12)
    assert other.fit(train, epochs=18, batch_size=144, lr=0.02) == losses
    torch.testing.assert_close(other(ids, ids), (users, items))
    assert model.retrieve_top_k("cold", 4, set()) == []
    assert model.score_candidates("cold", ["audio/item1"]).tolist() == [0.0]
    assert model.score_candidates("audio0", ["unseen"]).tolist() == [0.0]
    excluded = {"audio/item0", "image/item0"}
    ranked = model.retrieve_top_k("audio0", 8, excluded)
    assert len(ranked) == 8 and excluded.isdisjoint(dict(ranked))
    np.testing.assert_allclose(
        list(dict(ranked).values()), model.score_candidates("audio0", list(dict(ranked))), atol=1e-6
    )
    model.save(tmp_path / "tower.pt")
    loaded = TwoTowerModel.load(tmp_path / "tower.pt")
    assert ranked == loaded.retrieve_top_k("audio0", 8, excluded)


def test_features_use_only_cutoff_and_survive_reload(graph, tmp_path):
    frame, repos = graph
    cutoff = pd.Timestamp("1970-01-04", tz="UTC")
    future = frame.iloc[[-1]].assign(user_id="future", repo_full_name="future/only")
    repos = pd.concat(
        [
            repos,
            repos.iloc[[0]].assign(repo_full_name="other/external", description="extraneousword"),
        ]
    )
    builder = FeatureBuilder.fit(pd.concat([frame, future]), repos, cutoff)
    assert "extraneousword" not in builder.vectorizer.vocabulary_
    assert "future" not in builder.tower.users
    names = ["audio/item0", "future/only"]
    x = builder.transform("audio0", names)
    assert x.shape == (2, 10) and np.isfinite(x).all()
    row = dict(zip(FEATURE_NAMES, x[0], strict=True))
    assert row["repo_popularity_log"] == pytest.approx(np.log1p(4))
    assert row["user_activity_log"] == pytest.approx(np.log1p(4))
    assert row["repo_recent_velocity"] == 0.25
    assert row["repo_recency_hours"] == 0
    assert row["repo_fork_ratio"] == 0.5
    assert row["metadata_stars_log"] == pytest.approx(np.log1p(3))
    assert row["has_permissive_license"] == 1
    assert row["cooccurrence_score"] > 0 and row["text_tfidf_sim"] > 0
    assert not builder.transform("future", ["future/only"]).any()
    query = builder.transform("cold", ["audio/item0", "video/item0"], query_text="video")
    assert query[1, -1] > query[0, -1]
    builder.save(tmp_path)
    np.testing.assert_array_equal(FeatureBuilder.load(tmp_path).transform("audio0", names), x)
    changes = repos.loc[repos.repo_full_name == "audio/item0"].assign(
        timestamp=pd.Timestamp("1970-01-05", tz="UTC"),
        stars_count=10000,
        license="GPL-3.0",
        description="latervocabulary",
    )
    snapshots = pd.concat([repos.assign(timestamp=cutoff), changes])
    dated = FeatureBuilder.fit(frame, snapshots, cutoff)
    np.testing.assert_array_equal(dated.transform("audio0", names), x)
    assert "latervocabulary" not in dated.vectorizer.vocabulary_


@pytest.mark.filterwarnings("error::lightgbm.basic.LGBMDeprecationWarning")
def test_ranker_uses_base_for_groups_and_full_train_for_serving(graph, monkeypatch):
    frame, repos = graph
    # Give the last train timestamp and each holdout its own user and repository.
    frame = frame.copy()
    timestamps = frame.timestamp.unique()
    for day, name in ((7, "rank"), (8, "val"), (9, "test")):
        row = frame.index[frame.timestamp == timestamps[day]][0]
        frame.loc[row, ["user_id", "repo_full_name"]] = [name, f"{name}/only"]
    train = frame[frame.timestamp < timestamps[8]]
    val = frame[frame.timestamp == timestamps[8]]
    test = frame[frame.timestamp == timestamps[9]]
    updates = pd.DataFrame(
        {
            "repo_full_name": "rank/only",
            "timestamp": timestamps[7:],
            "description": ["rankword", "valword", "testword"],
        }
    )
    snapshots = pd.concat([repos.assign(timestamp=timestamps[0]), updates])
    model = TwoStageRecommender()
    groups = model._groups
    group_windows = []

    def record_groups(window, training):
        group_windows.append((training, window.timestamp.min(), window.timestamp.max()))
        assert model.features.train_end_ts == timestamps[5]
        assert "rank" not in model.features.tower.users
        assert "rank" not in model.popularity.history
        return groups(window, training)

    monkeypatch.setattr(model, "_groups", record_groups)
    model.fit(train, val, snapshots)
    assert group_windows == [
        (True, timestamps[6], timestamps[7]),
        (False, timestamps[8], timestamps[8]),
    ]
    features = model.features
    assert (
        features.train_end_ts == train.timestamp.max() < val.timestamp.min() < test.timestamp.min()
    )
    expected_history = train.groupby("user_id").repo_full_name.agg(set).to_dict()
    assert (
        model.history
        == model.popularity.history
        == features.cooccurrence.history
        == expected_history
    )
    assert set(features.tower.users) == set(features.user_activity) == set(expected_history)
    assert (
        set(features.tower.repos) == set(model.popularity.popularity) == set(train.repo_full_name)
    )
    assert features.user_activity["rank"] == pytest.approx(np.log1p(1))
    assert "rankword" in features.vectorizer.vocabulary_
    assert {"valword", "testword"}.isdisjoint(features.vectorizer.vocabulary_)


def test_stage2_receives_rrf_pool_with_all_cooccurrence_candidates(graph):
    frame, _ = graph
    model = TwoStageRecommender()
    cooc = [f"cooc/{i:03}" for i in range(100)]
    popular = [f"popular/{i:03}" for i in range(59)] + [cooc[-1]]
    tower = [f"tower/{i:03}" for i in range(59)] + [cooc[-1]]
    user = "audio0"
    model.history = {user: set()}
    model.popularity = Mock(history=model.history)
    model.popularity.recommend.return_value = popular
    model.features = Mock()
    model.features.cooccurrence.recommend.return_value = cooc
    model.features.tower.retrieve_top_k.return_value = [(r, 0.0) for r in tower]
    model.features.transform.return_value = np.zeros((150, len(FEATURE_NAMES)))
    model.booster = Mock()
    model.booster.predict.return_value = np.zeros(150)
    events = frame[frame.user_id == user]
    evaluate(model, events.iloc[:8], events.iloc[[8]], events.iloc[[9]])
    model.features.cooccurrence.recommend.assert_called_once_with(user, 100)
    model.popularity.recommend.assert_called_once_with(user, 60)
    model.features.tower.retrieve_top_k.assert_called_once_with(user, 60, set())
    ranked_user, pool = model.features.transform.call_args.args
    assert ranked_user == user
    assert len(pool) == len(set(pool)) == 150
    assert set(pool) == set(cooc + popular[:25] + tower[:25])
    # Three low source ranks together beat any single rank-one hit under RRF.
    assert pool[:4] == [cooc[-1], cooc[0], popular[0], tower[0]]
    model.booster.predict.assert_called_once_with(
        model.features.transform.return_value, num_threads=1
    )


def test_ranker_groups_attributions_and_atomic_checkpoint(graph, tmp_path, monkeypatch):
    frame, repos = graph
    train, val = frame.iloc[:252], frame.iloc[252:288]
    model = TwoStageRecommender(retrieval_k=20, stage2_pool_size=25)
    with pytest.raises(ValueError, match="validation"):
        model.fit(train, train, repos)
    model.fit(train, val, repos)
    assert model.features.train_end_ts == train.timestamp.max()
    candidates = model.retrieve("audio0")
    assert candidates and set(candidates).isdisjoint(
        train[train.user_id == "audio0"].repo_full_name
    )
    ranked = model.rank_with_attributions("audio0", candidates)
    x = model.features.transform("audio0", [repo for repo, _, _ in ranked])
    contribs = model.booster.predict(x, pred_contrib=True, num_threads=1)
    for (_, score, attrs), contrib in zip(ranked, contribs, strict=True):
        assert len(attrs) == 5 and all(isinstance(a, FeatureAttribution) for a in attrs)
        assert score == pytest.approx(contrib.sum())
        indices = np.argsort(-abs(contrib[:-1]), kind="stable")
        assert [a.feature for a in attrs] == [FEATURE_NAMES[i] for i in indices[:5]]
        np.testing.assert_allclose([a.contribution for a in attrs], contrib[indices[:5]])
        # This fixture varies only collaborative and text scores within each group.
        assert sum(a.contribution for a in attrs) == pytest.approx(score - contrib[-1])
    model.save(tmp_path)
    manifest = (tmp_path / "manifest.json").read_bytes()
    restored = TwoStageRecommender.load(tmp_path)
    assert restored.stage2_pool_size == 25
    assert restored.retrieve("audio0") == candidates
    assert restored.rank_with_attributions("audio0", candidates) == ranked

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(model.features, "save", fail)
    with pytest.raises(OSError):
        model.save(tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    assert TwoStageRecommender.load(tmp_path).retrieve("audio0") == candidates


def test_cli_tracking_and_promotion(graph, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    df, repos = graph
    df.to_parquet("events.parquet")
    repos.to_parquet("repos.parquet")
    uri = "sqlite:///tracking.db"
    args = [
        "--interactions",
        "events.parquet",
        "--repos",
        "repos.parquet",
        "--tracking-uri",
        uri,
        "--artifact-dir",
        "artifacts/latest",
        "--promote",
    ]
    old_uri = mlflow.get_tracking_uri()
    try:
        main([*args, "--min-ndcg-10", "0"])
        champion = tmp_path / "artifacts/champion/manifest.json"
        previous = champion.read_bytes()
        manifest = json.loads(previous)
        assert manifest["offline_metrics"]["test_ndcg_10"] > 0
        assert manifest["feature_names"] == list(FEATURE_NAMES)
        assert "Stage-1 Hybrid" in capsys.readouterr().out
        main([*args, "--min-ndcg-10", str(manifest["offline_metrics"]["test_ndcg_10"])])
        assert champion.read_bytes() == previous
        client = mlflow.MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name("radar-rfc-recsys")
        with mlflow.start_run(
            experiment_id=experiment.experiment_id, run_name="PopularityRecommender"
        ):
            mlflow.log_param(
                "data_sha256",
                hashlib.sha256((tmp_path / "events.parquet").read_bytes()).hexdigest(),
            )
            mlflow.log_metrics({"val_ndcg_10": 1.0, "test_ndcg_10": 1.0})
        main(args)
        assert champion.read_bytes() == previous
        runs = client.search_runs([experiment.experiment_id])
        stages = sorted(r.data.tags["stage"] for r in runs if "stage" in r.data.tags)
        assert stages == ["champion", "rejected", "rejected"]
        # The immutable candidate path logged for a run still loads after later saves.
        first = next(r for r in runs if r.data.tags.get("stage") == "champion")
        saved = TwoStageRecommender.load(Path(first.data.params["artifact_path"]))
        assert saved.model_version == manifest["model_version"]
        # Compare against a known logged baseline on both axes, including a single-axis loss.
        with mlflow.start_run(
            experiment_id=experiment.experiment_id, run_name="PopularityRecommender"
        ):
            mlflow.log_param("data_sha256", "fixture")
            mlflow.log_metrics({"val_ndcg_10": 0.2, "test_ndcg_10": 0.3})
        with mlflow.start_run(experiment_id=experiment.experiment_id):
            saved.offline_metrics.update(val_ndcg_10=0.25, test_ndcg_10=0.4)
            assert promote(saved, champion.parent, experiment.experiment_id, "fixture", None)
            promoted = champion.read_bytes()
            saved.offline_metrics["val_ndcg_10"] = 0.19
            assert not promote(saved, champion.parent, experiment.experiment_id, "fixture", None)
            assert champion.read_bytes() == promoted
        with pytest.raises(FileNotFoundError):
            main(["--interactions", "missing.parquet", "--repos", "repos.parquet"])
    finally:
        mlflow.set_tracking_uri(old_uri)
