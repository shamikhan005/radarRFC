import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST
from prometheus_client.parser import text_string_to_metric_families
from test_agent_graph import (
    FIRST,
    INPUT,
    SECOND,
    FakeGitHubPublisher,
    FakeRecSysClient,
    FakeRepoProfiler,
    FakeRFCDrafter,
    FakeSandboxRunner,
    report,
)
from test_recsys_api import REQUEST, artifacts  # noqa: F401 (shared pytest fixture)

from evals.build_ci_fixture import build_fixture
from services.agent import telemetry
from services.agent.api import create_agent_app
from services.agent.ports import AgentDependencies
from services.recsys.api import create_app

FIXTURES = Path(__file__).resolve().parents[1] / "evals" / "fixtures"


def scrape(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"] == CONTENT_TYPE_LATEST
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def test_recsys_metrics(artifacts, tmp_path):  # noqa: F811
    champion = artifacts / "champion"
    with TestClient(create_app(champion, artifacts / "challenger", tmp_path / "db")) as client:
        assert client.post("/v1/recommend", json={}).status_code == 422
        result = client.post("/v1/recommend", json=REQUEST).json()
        event = {
            "request_id": result["request_id"],
            "repo_full_name": result["candidates"][0]["repo_full_name"],
            "action": "approve",
            "reward": 1,
        }
        assert client.post("/v1/feedback", json=event).status_code == 200
        assert (
            client.post("/v1/feedback", json=event | {"request_id": "missing"}).status_code == 404
        )
        values = scrape(client)
        for name, label, value in [
            ("recsys_recommend_requests_total", "status", "200"),
            ("recsys_recommend_requests_total", "status", "422"),
            ("recsys_feedback_events_total", "action", "approve"),
        ]:
            assert values[name, ((label, value),)] == 1
        assert values["recsys_recommend_latency_seconds_count", ()] == 2
        for metric in (
            "recsys_bandit_updates_total",
            "recsys_shadow_kendall_tau",
            "recsys_shadow_latency_seconds_count",
        ):
            assert values[metric, ()] == 1
    with TestClient(create_app(champion, db_path=tmp_path / "db")) as second:
        assert scrape(second)["recsys_recommend_latency_seconds_count", ()] == 0


@pytest.mark.parametrize("stream", [False, True])
def test_durable_trace_and_agent_metrics(tmp_path, stream):
    deps = AgentDependencies(
        FakeRepoProfiler(),
        FakeRecSysClient([FIRST]),
        FakeSandboxRunner([report(FIRST)]),
        FakeRFCDrafter(),
        FakeGitHubPublisher(),
    )
    db = tmp_path / "agent.db"
    with TestClient(create_agent_app(deps, db)) as client:
        assert client.get("/v1/runs/missing/trace").status_code == 404
        if stream:
            reply = client.post("/v1/runs/stream", json=INPUT)
            run = json.loads(reply.text.split("data: ")[-1])
        else:
            run = client.post("/v1/runs", json=INPUT).json()
        path = "/v1/runs/" + run["run_id"]
        trace = client.get(path + "/trace").json()
        assert trace["run_id"] == run["run_id"]
        first = trace["spans"]
        assert [s["node"] for s in first] == [
            "profile_target_repo",
            "query_recsys",
            "sandbox_validate",
            "critic_router",
            "draft_rfc",
            "approval_gate",
        ]
        assert first[-1]["summary"] == "Awaiting decision"
        assert scrape(client)["agent_runs_total", (("status", "interrupted"),)] == 1
    with TestClient(create_agent_app(deps, db)) as client:
        assert client.get(path + "/trace").json()["spans"] == first
        assert (
            client.post(
                path + "/decision", json={"action": "revise", "feedback": "Add tests"}
            ).status_code
            == 200
        )
        assert client.post(path + "/decision", json={"action": "approve"}).status_code == 200
        assert client.post(path + "/decision", json={"action": "approve"}).status_code == 409
        spans = client.get(path + "/trace").json()["spans"]
        assert spans[: len(first)] == first
        assert [s["node"] for s in spans[len(first) :]] == [
            "approval_gate",
            "draft_rfc",
            "approval_gate",
            "approval_gate",
            "execute_github_rfc",
        ]
        times = [datetime.fromisoformat(s["started_at"]) for s in spans]
        assert times == sorted(times)
        assert all(s["duration_ms"] >= 0 and s["summary"] for s in spans)
        values = scrape(client)
        for action in ("approve", "revise"):
            assert values["agent_decisions_total", (("action", action),)] == 1
        assert values["agent_node_latency_seconds_count", (("node", "approval_gate"),)] == 3
        assert values["agent_runs_total", (("status", "completed"),)] == 1
        assert ("agent_runs_total", (("status", "interrupted"),)) not in values
        assert ("agent_sandbox_checks_total", (("outcome", "passed"),)) not in values


@pytest.mark.parametrize(
    ("failure", "outcome"),
    [
        ({"license_ok": False}, "license_rejected"),
        ({"dependency_conflict": True}, "dependency_conflict"),
        ({"smoke_test_passed": False}, "smoke_failed"),
    ],
)
def test_sandbox_metrics(tmp_path, failure, outcome):
    deps = AgentDependencies(
        FakeRepoProfiler(),
        FakeRecSysClient([FIRST, SECOND]),
        FakeSandboxRunner([report(FIRST, **failure), report(SECOND)]),
        FakeRFCDrafter(),
        FakeGitHubPublisher(),
    )
    with TestClient(create_agent_app(deps, tmp_path / "agent.db")) as client:
        run = client.post("/v1/runs", json=INPUT).json()
        assert (
            client.post(f"/v1/runs/{run['run_id']}/decision", json={"action": "reject"}).status_code
            == 200
        )
        values = scrape(client)
        for label in ("passed", outcome):
            assert values["agent_sandbox_checks_total", (("outcome", label),)] == 1
        assert values["agent_decisions_total", (("action", "reject"),)] == 1


def test_langfuse_optional(monkeypatch):
    load = Mock(side_effect=ModuleNotFoundError("langfuse"))
    monkeypatch.setattr(telemetry, "import_module", load)
    credentials = {"LANGFUSE_PUBLIC_KEY": "test-public", "LANGFUSE_SECRET_KEY": "test-secret"}
    for key, value in credentials.items():
        assert telemetry.build_langfuse_callbacks({key: value}) == []
    load.assert_not_called()
    assert telemetry.build_langfuse_callbacks(credentials) == []
    sdk, integration = Mock(), Mock()
    load.side_effect = [sdk, integration]
    handlers = telemetry.build_langfuse_callbacks(
        credentials | {"LANGFUSE_HOST": "https://example.test"}
    )
    sdk.Langfuse.assert_called_once_with(
        public_key="test-public", secret_key="test-secret", base_url="https://example.test"
    )
    integration.CallbackHandler.assert_called_once_with(public_key="test-public")
    assert handlers == [integration.CallbackHandler.return_value]


def test_fixture_is_reproducible_from_real_core(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_fixture(tmp_path, tmp_path / "rebuilt")
    for source, filename in [
        ("real_gh_sample.parquet", "interactions.parquet"),
        ("real_repos_sample.parquet", "repos.parquet"),
    ]:
        shutil.copyfile(FIXTURES / source, tmp_path / filename)
    build_fixture(tmp_path, tmp_path / "rebuilt")
    assert sum(p.stat().st_size for p in FIXTURES.iterdir()) < 300_000
    for path in FIXTURES.glob("*.parquet"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(path), pd.read_parquet(tmp_path / "rebuilt" / path.name)
        )
    events = pd.read_parquet(FIXTURES / "real_gh_sample.parquet")
    assert events.timestamp.is_monotonic_increasing
    assert (events.timestamp.max() - events.timestamp.min()).total_seconds() > 23 * 3600
    for column in ("user_id", "repo_full_name"):
        assert events.groupby(column).size().min() >= 4


@pytest.mark.parametrize(("threshold", "exit_code"), [("0.01", 0), ("0.99", 1)])
def test_regression_cli(threshold, exit_code):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.recsys_regression",
            "--interactions",
            str(FIXTURES / "real_gh_sample.parquet"),
            "--repos",
            str(FIXTURES / "real_repos_sample.parquet"),
            "--min-test-ndcg",
            threshold,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    for method in ("PopularityRecommender", "ItemCooccurrenceRecommender", "TwoStageRecommender"):
        assert f"| {method} |" in result.stdout
