import hashlib
from math import log2

import mlflow
import pandas as pd
import pytest

from services.recsys.baselines import ItemCooccurrenceRecommender, PopularityRecommender, main
from services.recsys.metrics import evaluate_rankings, mrr_at_k, ndcg_at_k, recall_at_k
from services.recsys.splits import temporal_train_val_test_split


def test_temporal_split_keeps_ties_together_and_preserves_every_row():
    days = [2, 2, 3, 1, 2, 3, 1, 4, 2, 5]
    frame = pd.DataFrame(
        {"timestamp": pd.to_datetime(days, unit="D", utc=True), "event": range(len(days))}
    )
    train, val, test = temporal_train_val_test_split(frame, 0.4, 0.3)
    assert train.timestamp.max() < val.timestamp.min()
    assert val.timestamp.max() < test.timestamp.min()
    assert pd.concat([train, val, test]).timestamp.is_monotonic_increasing
    assert sorted(pd.concat([train, val, test]).event) == list(range(len(days)))
    for split in (train, val, test):
        assert list(split.event[split.timestamp.duplicated(keep=False)]) == sorted(
            split.event[split.timestamp.duplicated(keep=False)],
            key=lambda i: (days[i], i),
        )


def test_temporal_split_fractions_and_impossible_windows():
    frame = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=20, tz="UTC")})
    assert [len(part) for part in temporal_train_val_test_split(frame)] == [14, 3, 3]
    for fractions in [(0, 0.5), (0.8, 0.3), (0.5, -0.2)]:
        with pytest.raises(ValueError):
            temporal_train_val_test_split(frame, *fractions)
    with pytest.raises(ValueError):
        temporal_train_val_test_split(frame.iloc[:2])
    frame.loc[0, "timestamp"] = pd.NaT
    with pytest.raises(ValueError):
        temporal_train_val_test_split(frame)


def test_metrics_match_hand_calculation_and_count_a_repeated_item_only_once():
    ranked = ["miss", "a", "a", "b", "c"]
    truth = {"a", "b", "c"}
    assert recall_at_k(ranked, truth, 4) == pytest.approx(2 / 3)
    assert ndcg_at_k(ranked, truth, 4) == pytest.approx(
        (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3) + 1 / log2(4))
    )
    assert mrr_at_k(ranked, truth, 4) == 0.5
    for metric in (recall_at_k, ndcg_at_k, mrr_at_k):
        assert metric(ranked, set(), 2) == 0
        assert metric(ranked, truth, 0) == 0
        assert metric(ranked, truth, 1) == 0
    result = evaluate_rankings(
        {"hit": ["x"], "empty": ["x"]}, {"hit": {"x"}, "missing": {"y"}, "empty": set()}, ks=(1,)
    )
    assert result == {"recall_1": 0.5, "ndcg_1": 0.5, "mrr_1": 0.5}


def test_cooccurrence_beats_popularity_on_held_out_cluster_neighbors():
    edges = [
        ("a1", "a/x"),
        ("a1", "a/y"),
        ("a2", "a/x"),
        ("b1", "b/x"),
        ("b1", "b/y"),
        ("b2", "b/x"),
    ]
    edges += [(f"fan{i}", "org/main") for i in range(5)]
    train = pd.DataFrame(edges, columns=["user_id", "repo_full_name"])
    truth = {"a2": {"a/y"}, "b2": {"b/y"}}
    scores = []
    for model in (PopularityRecommender(), ItemCooccurrenceRecommender()):
        model.fit(train)
        rankings = {user: model.recommend(user, 10) for user in truth}
        for user, ranking in rankings.items():
            assert set(ranking).isdisjoint(train[train.user_id == user].repo_full_name)
            assert len(ranking) == len(set(ranking))
        assert model.recommend("cold", 1) == ["org/main"]
        assert model.recommend("a2", 0) == []
        scores.append(evaluate_rankings(rankings, truth, (1,))["ndcg_1"])
    assert scores == [0.0, 1.0]


def test_cosine_uses_binary_edges_and_normalizes_for_item_popularity():
    # With seed s, common c has two shared users and rare r has one.
    # After normalizing, 1/sqrt(1) > 2/sqrt(9). Repeated events are one edge.
    edges = [
        ("target", "s"),
        ("one", "s"),
        ("one", "c"),
        ("two", "s"),
        ("two", "c"),
        ("rare", "s"),
        ("rare", "r"),
    ] + [(f"fan{i}", "c") for i in range(7)]
    edges += [("one", "c")] * 10
    model = ItemCooccurrenceRecommender()
    model.fit(pd.DataFrame(edges, columns=["user_id", "repo_full_name"]))
    assert model.recommend("target", 2) == ["r", "c"]


def test_baseline_cli_logs_two_train_only_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rows = [("train", "org/a")] * 12 + [("other", "org/b")] * 2
    rows += [("new", "org/a"), ("new", "org/unseen"), ("new", "org/a")] * 2
    frame = pd.DataFrame(rows, columns=["user_id", "repo_full_name"])
    frame["timestamp"] = pd.date_range("2026-01-01", periods=len(frame), tz="UTC")
    path = tmp_path / "interactions.parquet"
    frame.to_parquet(path)
    uri = "sqlite:///tracking.db"
    old_uri = mlflow.get_tracking_uri()
    try:
        main(["--interactions", str(path), "--tracking-uri", uri, "--experiment", "baseline-test"])
        client = mlflow.MlflowClient(tracking_uri=uri)
        runs = client.search_runs([client.get_experiment_by_name("baseline-test").experiment_id])
    finally:
        mlflow.set_tracking_uri(old_uri)
    assert len(runs) == 2
    output = capsys.readouterr().out
    for run in runs:
        assert run.info.run_name in output
        params = run.data.params
        assert params["data_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert (params["train_interactions"], params["train_users"], params["train_repos"]) == (
            "14",
            "2",
            "2",
        )
        assert params["train_end"] < params["val_start"] <= params["val_end"] < params["test_start"]
        for split in ("val", "test"):
            assert run.data.metrics[f"{split}_recall_50"] == 0.5
            assert run.data.metrics[f"{split}_mrr_10"] == 1.0
            assert run.data.metrics[f"{split}_ndcg_10"] == pytest.approx(1 / (1 + 1 / log2(3)))
