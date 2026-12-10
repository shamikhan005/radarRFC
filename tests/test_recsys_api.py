import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from services.recsys.api import create_app, main, ranking_agreement
from services.recsys.bandit import LinUCBBandit
from services.recsys.features import FEATURE_NAMES
from services.recsys.ranker import TwoStageRecommender
from shared.schemas import RecommendRequest


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    names = [f"tools/pkg{i}" for i in range(12)]
    rows = [
        (
            f"user{i}",
            names[(i + day) % 12],
            day,
            "WatchEvent",
        )
        for day in range(9)
        for i in range(12)
    ]
    events = pd.DataFrame(rows, columns=["user_id", "repo_full_name", "timestamp", "event_type"])
    events["timestamp"] = pd.to_datetime(events.timestamp, unit="D", utc=True)
    catalog = pd.DataFrame(
        {
            "repo_full_name": names,
            "description": ["audio", "optics"] * 6,
            "language": ["Python"] * 8 + ["Rust", "JavaScript", "Python", "Python"],
            "license": ["MIT"] * 10 + ["GPL-3.0", None],
            "stars_count": [300_000, 2, 0, 4, 5, 32, 64, 128, 256, 512, 1024, 2048],
        }
    )
    catalog.loc[7, "description"] = "quantized inference library for FastAPI"
    model = TwoStageRecommender(retrieval_k=12)
    train = events.iloc[:96]
    model.fit(
        pd.concat([train, train[train.repo_full_name == names[0]]]), events.iloc[96:], catalog
    )
    model.model_version = "champion-v1"
    model.save(root / "champion")
    model.model_version = "challenger-v1"
    model.save(root / "challenger")
    return root


REQUEST = {
    "prompt": "audio",
    "repo_profile": {"repo_url": "https://example.org/demo", "dependencies": ["optics"]},
    "top_k": 2,
}


def test_bandit_scores_and_roundtrip():
    X = np.array([[1.0, 2.0], [1.0, 1.9], [0.0, 0.0]])
    for reward in (1.0, -1.0):
        model = LinUCBBandit(2)
        before = model.score_batch(X)
        np.testing.assert_allclose(before, 0.25 * np.linalg.norm(X, axis=1))
        model.update(X[0], reward)
        A = np.eye(2) + np.outer(X[0], X[0])
        inv = np.linalg.inv(A)
        expected = X @ inv @ (reward * X[0]) + 0.25 * np.sqrt(np.diag(X @ inv @ X.T))
        np.testing.assert_allclose(model.score_batch(X), expected)
        assert reward * (expected[1] - before[1]) > 0
        restored = LinUCBBandit.from_state(json.loads(json.dumps(model.to_state())))
        np.testing.assert_array_equal(restored.score_batch(X), model.score_batch(X))
        assert restored.update_count == 1


@pytest.mark.parametrize(
    "vector,reward", [([1], 0), ([1, np.inf], 0), ([1, 2], np.nan), ([1, 2], 1.1), ([1, 2], -1.1)]
)
def test_invalid_update_is_atomic(vector, reward):
    model = LinUCBBandit(2)
    initial = model.to_state()
    with pytest.raises(ValueError):
        model.update(np.array(vector), reward)
    assert initial == model.to_state()


def test_request_features_and_legacy_catalog(artifacts):
    model = TwoStageRecommender.load(artifacts / "champion")
    request = RecommendRequest.model_validate(REQUEST)
    items, X = model.rank_candidates_for_request(request)
    names = [item.repo_full_name for item in items]
    assert set(names) == {f"tools/pkg{i}" for i in (0, 4, 5, 6, 7)}
    assert items[names.index("tools/pkg4")].description == "audio"
    assert items[names.index("tools/pkg4")].license == "MIT"
    np.testing.assert_array_equal(X, model.features.transform("default", names, "audio optics"))
    model.features.catalog = model.features.catalog[["stars", "text", "license"]]
    items, X = model.rank_candidates_for_request(request)
    assert len(items) == len(X) == 12 and all(item.license is None for item in items)


@pytest.mark.parametrize(
    "python_version,top_k,expected",
    [
        ("3.12", 5, {0, 4, 5, 6, 7}),
        ("3.12", 8, set(range(8))),
        ("3.12", 9, {*range(8), 11}),
        ("3.12", 10, {*range(8), 10, 11}),
        ("3.12", 11, {*range(10), 11}),
        ("", 2, {0, 4, 5, 6, 7, 8, 9}),
    ],
)
def test_serving_profile_filters(artifacts, python_version, top_k, expected):
    model = TwoStageRecommender.load(artifacts / "champion")
    request = RecommendRequest.model_validate(REQUEST | {"top_k": top_k})
    request.repo_profile.python_version = python_version
    request.repo_profile.allowed_licenses = ["mit"]
    items, _ = model.rank_candidates_for_request(request)
    assert {item.repo_full_name for item in items} == {f"tools/pkg{i}" for i in expected}


def test_cold_prompt_retrieves_and_boosts_match(artifacts):
    model = TwoStageRecommender.load(artifacts / "champion")
    model.retrieval_k = 1
    popular, target = "tools/pkg0", "tools/pkg7"
    request = RecommendRequest.model_validate(
        REQUEST | {"prompt": "quantized inference", "top_k": 1}
    )
    request.repo_profile.dependencies = []
    assert model.retrieve(request.user_id) == [popular]
    assert model.features.retrieve_by_query("quantized", allowed_repos={popular}) == []
    items, x = model.rank_candidates_for_request(request)
    assert [item.repo_full_name for item in items] == [target, popular]
    raw = model.booster.predict(x, raw_score=True, num_threads=1)
    text_bonus = 2 * x[:, FEATURE_NAMES.index("text_tfidf_sim")]
    assert 0 < text_bonus[0] <= 2 and text_bonus[1] == 0
    stars_log = x[:, FEATURE_NAMES.index("metadata_stars_log")]
    assert stars_log[1] > stars_log[0]
    match_bonus = text_bonus[0] + 0.05 * stars_log[0]
    assert items[0].recsys_score == pytest.approx(raw[0] + match_bonus)
    assert {a.feature: a.contribution for a in items[0].attributions}[
        "prompt_relevance_boost"
    ] == pytest.approx(match_bonus)
    assert items[1].recsys_score == pytest.approx(raw[1])
    assert all(a.feature != "prompt_relevance_boost" for a in items[1].attributions)


def test_prompt_ranks_upstream_above_zero_star_fork_with_copied_description(artifacts):
    model = TwoStageRecommender.load(artifacts / "champion")
    fork, upstream = "tools/pkg2", "tools/pkg4"
    catalog = model.features.catalog
    assert catalog.loc[[fork, upstream], "stars_count"].tolist() == [0, 5]
    assert catalog.loc[fork, "description"] == catalog.loc[upstream, "description"] == "audio"
    # Six requested results admit low-star repos. Tie the model predictions to
    # isolate the serving bonus from any preference already learned by LightGBM.
    request = RecommendRequest.model_validate(REQUEST | {"top_k": 6})
    model.booster = Mock()
    model.booster.predict.side_effect = lambda x, pred_contrib=False, **_: (
        np.zeros((len(x), len(FEATURE_NAMES) + 1)) if pred_contrib else np.zeros(len(x))
    )
    items, x = model.rank_candidates_for_request(request)
    names = [item.repo_full_name for item in items]
    first, second = names.index(upstream), names.index(fork)
    similarity = x[:, FEATURE_NAMES.index("text_tfidf_sim")]
    assert similarity[first] == pytest.approx(similarity[second]) and similarity[first] > 0
    assert first < second
    assert items[first].recsys_score - items[second].recsys_score == pytest.approx(
        0.05 * np.log1p(5)
    )


def test_query_index_loads_legacy_catalog_only_rows(artifacts, tmp_path):
    model = TwoStageRecommender.load(artifacts / "champion")
    # Legacy artifacts stored TF-IDF rows only for repos with training interactions.
    catalog = model.features.catalog.drop(columns=["language", "stars_count"])
    extra = "external/inference"
    catalog.loc[extra] = catalog.loc["tools/pkg7"]
    model.features.catalog = catalog.sort_index()
    model.save(tmp_path)
    restored = TwoStageRecommender.load(tmp_path)
    features = restored.features
    assert (features.catalog.stars_count == 0).all()
    matches = features.retrieve_by_query("quantized", k=1)
    assert [name for name, _ in matches] == [extra]
    assert matches[0][1] == pytest.approx(features.transform("cold", [extra], "quantized")[0, -1])
    items, _ = restored.rank_candidates_for_request(RecommendRequest.model_validate(REQUEST))
    assert {item.repo_full_name for item in items} == {f"tools/pkg{i}" for i in range(10)}


def test_warm_prompt_excludes_seen_and_boosts_matches(artifacts):
    model = TwoStageRecommender.load(artifacts / "champion")
    request = RecommendRequest.model_validate(REQUEST | {"user_id": "user1"})
    items, x = model.rank_candidates_for_request(request)
    assert x[:, FEATURE_NAMES.index("text_tfidf_sim")].max() > 0
    assert model.history["user1"].isdisjoint(item.repo_full_name for item in items)
    for item, row in zip(items, x, strict=True):
        attrs = {a.feature: a.contribution for a in item.attributions}
        similarity = row[FEATURE_NAMES.index("text_tfidf_sim")]
        stars_log = row[FEATURE_NAMES.index("metadata_stars_log")]
        expected = 2 * similarity + (0.05 * stars_log if similarity > 0 else 0)
        assert attrs.get("prompt_relevance_boost", 0) == pytest.approx(expected)


def test_blank_prompt_backfills_filtered_pool_and_skips_boost(artifacts):
    model = TwoStageRecommender.load(artifacts / "champion")
    model.retrieval_k = 1
    request = RecommendRequest.model_validate(REQUEST | {"prompt": "  "})
    request.repo_profile.allowed_licenses = ["gpl-3.0"]
    items, _ = model.rank_candidates_for_request(request)
    assert {item.repo_full_name for item in items} == {"tools/pkg10", "tools/pkg11"}
    assert all(a.feature != "prompt_relevance_boost" for item in items for a in item.attributions)


@pytest.mark.parametrize("endpoint", ["/v1/health", "/v1/telemetry"])
def test_browser_cors(artifacts, tmp_path, endpoint):
    origin = "http://localhost:3000"
    with TestClient(create_app(artifacts / "champion", db_path=tmp_path / "state.db")) as client:
        response = client.get(endpoint, headers={"Origin": origin})
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
        assert (
            "access-control-allow-origin"
            not in client.get(endpoint, headers={"Origin": "https://unlisted.example"}).headers
        )


def test_feedback_closed_loop(artifacts, tmp_path):
    db = tmp_path / "nested" / "state.db"
    champion = artifacts / "champion"
    with TestClient(create_app(champion, artifacts / "missing", db)) as client:
        assert client.get("/v1/health").json() == {
            "status": "ok",
            "champion_version": "champion-v1",
            "challenger_version": None,
            "bandit_updates": 0,
        }
        response = client.post("/v1/recommend", json=REQUEST)
        assert response.status_code == 200
        served = response.json()
        assert served["model_version"] == "champion-v1"
        first, second = served["candidates"]
        model = TwoStageRecommender.load(champion)
        items, X = model.rank_candidates_for_request(RecommendRequest.model_validate(REQUEST))
        initial = LinUCBBandit()
        bonuses = initial.score_batch(X)
        order = sorted(range(len(items)), key=lambda i: -(items[i].recsys_score + bonuses[i]))
        assert [first["repo_full_name"], second["repo_full_name"]] == [
            items[i].repo_full_name for i in order[:2]
        ]
        for number, (candidate, reward) in enumerate(((first, -1.0), (second, 1.0)), start=1):
            i = order[number - 1]
            assert candidate["final_score"] == pytest.approx(items[i].recsys_score + bonuses[i])
            event = {
                "request_id": served["request_id"],
                "repo_full_name": candidate["repo_full_name"],
                "action": "approve" if reward > 0 else "reject",
                "user_id": "reviewer",
                "reward": reward,
                "reason": "reviewed",
                "created_at": "2024-01-10T00:00:00Z",
            }
            result = client.post("/v1/feedback", json=event)
            assert result.status_code == 200
            initial.update(X[i], reward)
            assert result.json() == {
                "status": "updated",
                "bandit_updates": number,
                "new_bandit_bonus": pytest.approx(initial.score_batch(X[[i]])[0]),
            }
        for overrides in (
            {"request_id": "unknown"},
            {"repo_full_name": items[order[2]].repo_full_name},
        ):
            assert client.post("/v1/feedback", json=event | overrides).status_code == 404
    with TestClient(create_app(champion, db_path=db)) as client:
        telemetry = client.get("/v1/telemetry").json()
        assert telemetry["bandit_updates"] == 2
        assert telemetry["recent_feedback"][0] == event
        assert telemetry["recent_shadow_logs"] == []
        after = client.post("/v1/recommend", json=REQUEST | {"top_k": 20}).json()
        assert after["request_id"] != served["request_id"]
        scores = {item["repo_full_name"]: item["bandit_bonus"] for item in after["candidates"]}
        assert scores[second["repo_full_name"]] - scores[first["repo_full_name"]] > (
            second["bandit_bonus"] - first["bandit_bonus"]
        )
        np.testing.assert_allclose(
            [scores[item.repo_full_name] for item in items], initial.score_batch(X)
        )
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_sandbox_failures_demote_only_the_failed_repo_and_cap_at_three(artifacts, tmp_path):
    db = tmp_path / "state.db"
    champion = artifacts / "champion"
    request = REQUEST | {"top_k": 5}
    with TestClient(create_app(champion, artifacts / "challenger", db, bandit_alpha=0)) as client:
        served = client.post("/v1/recommend", json=request).json()
        first, second, *_ = served["candidates"]
        failed_repo = first["repo_full_name"]
        # Zero rewards and zero exploration isolate the explicit failure penalty.
        event = {"request_id": served["request_id"], "reward": 0, "reason": "test"}
        assert (
            client.post(
                "/v1/feedback",
                json=event
                | {
                    "repo_full_name": second["repo_full_name"],
                    "action": "reject",
                },
            ).status_code
            == 200
        )
        for penalty in (2, 4, 6, 6):
            response = client.post(
                "/v1/feedback",
                json=event
                | {
                    "repo_full_name": failed_repo,
                    "action": "sandbox_fail",
                },
            )
            assert response.status_code == 200
            served = client.post("/v1/recommend", json=request | {"user_id": "another-user"}).json()
            event["request_id"] = served["request_id"]
            candidates = served["candidates"]
            assert failed_repo in [c["repo_full_name"] for c in candidates[1:]]
            for item in candidates:
                expected = penalty if item["repo_full_name"] == failed_repo else 0
                assert item["final_score"] == pytest.approx(
                    item["recsys_score"] + item["bandit_bonus"] - expected
                )
        shadow = client.get("/v1/telemetry").json()["recent_shadow_logs"][0]
        assert shadow["kendall_tau"] == pytest.approx(1)

    with TestClient(create_app(champion, db_path=db)) as client:
        result = client.post("/v1/recommend", json=REQUEST | {"top_k": 1}).json()
        assert result["candidates"][0]["repo_full_name"] != failed_repo


def test_shadow_telemetry(artifacts, tmp_path):
    with TestClient(
        create_app(artifacts / "champion", artifacts / "challenger", tmp_path / "log.db")
    ) as client:
        result = client.post("/v1/recommend", json=REQUEST).json()
        telemetry = client.get("/v1/telemetry").json()
        (log,) = telemetry["recent_shadow_logs"]
        assert log["request_id"] == result["request_id"]
        assert log["champion_version"] == telemetry["champion_version"] == "champion-v1"
        assert log["challenger_version"] == telemetry["challenger_version"] == "challenger-v1"
        assert log["kendall_tau"] == pytest.approx(1) and log["top5_overlap"] == 1
        assert log["champion_ms"] >= 0 and log["challenger_ms"] >= 0
        assert telemetry["counts"] == {
            "served_candidates": 2,
            "feedback_events": 0,
            "shadow_logs": 1,
        }


def test_shadow_failure_isolated(artifacts, tmp_path, monkeypatch, caplog):
    rank = TwoStageRecommender.rank_candidates_for_request

    def broken_challenger(self, request):
        if self.model_version == "challenger-v1":
            raise RuntimeError("shadow failure")
        return rank(self, request)

    monkeypatch.setattr(TwoStageRecommender, "rank_candidates_for_request", broken_challenger)
    with TestClient(
        create_app(artifacts / "champion", artifacts / "challenger", tmp_path / "log.db")
    ) as client:
        assert client.post("/v1/recommend", json=REQUEST).status_code == 200
        assert "shadow failure" in caplog.text


def test_ranking_agreement():
    assert ranking_agreement(["a", "b"], ["b", "a"]) == pytest.approx((-1, 1))
    assert ranking_agreement(["a", "b"], ["a", "c"]) == pytest.approx((1 / 3, 1 / 3))
    assert ranking_agreement(["a"], ["a"]) == (1, 1)
    assert ranking_agreement([], []) == (1, 1)


def test_missing_champion(tmp_path):
    with (
        pytest.raises(FileNotFoundError, match="champion"),
        TestClient(create_app(tmp_path / "champion", db_path=tmp_path / "log.db")),
    ):
        pass


def test_cli(artifacts, monkeypatch):
    serve = Mock()
    monkeypatch.setattr("services.recsys.api.uvicorn.run", serve)
    main(
        [
            "--champion-dir",
            str(artifacts / "champion"),
            "--challenger-dir",
            str(artifacts / "challenger"),
            "--port",
            "8001",
        ]
    )
    assert serve.call_args.kwargs["port"] == 8001
