import json
import runpy
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import Field
from test_agent_graph import (
    FIRST,
    INPUT,
    ISSUE,
    PROFILE,
    SECOND,
    FakeGitHubPublisher,
    FakeRecSysClient,
    FakeRepoProfiler,
    FakeRFCDrafter,
    FakeSandboxRunner,
    report,
)

from services.agent import api
from services.agent.adapters import (
    GitHubIssuePublisher,
    HttpRecSysClient,
    LangChainRFCDrafter,
    RepoFileProfiler,
    TemplateRFCDrafter,
    resolve_llm_config,
)
from services.agent.ports import AgentDependencies
from shared.schemas import (
    CandidateItem,
    FeatureAttribution,
    FeedbackEvent,
    RecommendRequest,
    SandboxReport,
)


def test_provider_resolution():
    groq = {"GROQ_API_KEY": "test-groq"}
    assert resolve_llm_config(groq) == (
        "test-groq",
        "https://api.groq.com/openai/v1",
        "openai/gpt-oss-120b",
    )
    both = {**groq, "OPENAI_API_KEY": "test-openai"}
    assert resolve_llm_config(both) == ("test-openai", None, "gpt-4o-mini")
    for env, key in [(groq, "test-groq"), (both, "test-openai")]:
        assert resolve_llm_config(
            {**env, "OPENAI_BASE_URL": "https://custom.test", "RADAR_LLM_MODEL": "custom"}
        ) == (key, "https://custom.test", "custom")
    with pytest.raises(RuntimeError, match="API_KEY"):
        resolve_llm_config({})


def test_http_recsys():
    request = RecommendRequest(prompt="recommend", repo_profile=PROFILE)
    event = FeedbackEvent(
        request_id="id", repo_full_name=FIRST.repo_full_name, action="approve", reward=1
    )
    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "request_id": "id",
                    "model_version": "one",
                    "candidates": [FIRST.model_dump()],
                },
            ),
            httpx.Response(204),
            httpx.Response(500),
            httpx.Response(500),
        ]
    )
    received = []

    def handler(req):
        received.append((req.method, str(req.url), json.loads(req.content)))
        return next(responses)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = HttpRecSysClient("https://rank.test/", http)
        assert client.recommend(request).candidates == [FIRST]
        client.send_feedback(event)
        assert received == [
            ("POST", "https://rank.test/v1/recommend", request.model_dump(mode="json")),
            ("POST", "https://rank.test/v1/feedback", event.model_dump(mode="json")),
        ]
        with pytest.raises(RuntimeError, match="500"):
            client.recommend(request)
        with pytest.raises(RuntimeError, match="500"):
            client.send_feedback(event)


def test_local_profile(tmp_path):
    profiler = RepoFileProfiler()
    with pytest.raises(RuntimeError):
        profiler.profile(str(tmp_path), "")
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(
        '[project]\nrequires-python = ">=3.11,<3.13"\ndependencies = ["httpx>=0.27"]'
    )
    profile = profiler.profile(str(tmp_path), "MIT only, please")
    assert (profile.dependencies, profile.python_version, profile.allowed_licenses) == (
        ["httpx>=0.27"],
        ">=3.11,<3.13",
        ["MIT"],
    )
    manifest.write_text("bad TOML [")
    with pytest.raises(RuntimeError, match="pyproject"):
        profiler.profile(str(tmp_path), "")
    manifest.unlink()
    (tmp_path / "requirements.txt").write_text("# requirements\nhttpx==0.28.1  # pinned\n")
    assert profiler.profile(str(tmp_path), "").dependencies == ["httpx==0.28.1"]


@pytest.mark.parametrize("repo", ["owner/repo", "https://github.com/owner/repo.git"])
def test_remote_profile(repo):
    urls = []

    def handler(req):
        assert req.headers["Authorization"] == "Bearer test-token"
        urls.append(req.url.path)
        if req.url.path.endswith("pyproject.toml"):
            return httpx.Response(404)
        return httpx.Response(200, text="rich==13.0\n")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        profile = RepoFileProfiler("test-token", http).profile(repo, "recommend a CLI")
    assert urls == [
        f"/repos/owner/repo/contents/{file}" for file in ("pyproject.toml", "requirements.txt")
    ]
    assert profile.dependencies == ["rich==13.0"]
    assert profile.allowed_licenses == PROFILE.allowed_licenses


def test_remote_profile_error():
    with (
        httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403))) as http,
        pytest.raises(RuntimeError, match="403"),
    ):
        RepoFileProfiler(client=http).profile("owner/repo", "")


class RecordingChat(FakeListChatModel):
    prompts: list[str] = Field(default_factory=list)

    def _call(self, messages, **kwargs):
        self.prompts.append("\n".join(m.content for m in messages))
        return super()._call(messages, **kwargs)


def test_llm_drafter():
    chat = RecordingChat(responses=["```python\nimport first\n```", "# An RFC"])
    drafter = LangChainRFCDrafter(llm=chat, max_log_chars=30)
    assert drafter.generate_smoke_script(PROFILE, FIRST) == "import first"
    failed = report(SECOND, dependency_conflict=True)
    failed.raw_logs = "old" * 2000 + "a" * 30
    failed.conflict_log = "old" * 2000 + "b" * 30
    winner = FIRST.model_copy(
        update={"attributions": [FeatureAttribution(feature="api_fit", contribution=0.876)]}
    )
    passed = report(winner)
    passed.import_time_ms, passed.peak_memory_mb = 12.345, 67.891
    assert (
        drafter.draft_rfc("pick one", PROFILE, winner, [failed, passed], "detail rollback")
        == "# An RFC"
    )
    prompt = chat.prompts[-1]
    for value in (
        "pick one",
        PROFILE.repo_url,
        "api_fit",
        "0.876",
        "12.345",
        "67.891",
        SECOND.repo_full_name,
        "detail rollback",
        "a" * 30,
        "b" * 30,
    ):
        assert value in prompt
    assert "oldold" not in prompt
    assert len(failed.raw_logs) > 5000


def test_template_drafter(tmp_path):
    drafter = TemplateRFCDrafter()
    item = FIRST.model_copy(
        update={
            "package_name": "httpx==0.28.1",
            "attributions": [FeatureAttribution(feature="fit", contribution=0.75)],
        }
    )
    script = tmp_path / "smoke.py"
    script.write_text(drafter.generate_smoke_script(PROFILE, item), encoding="utf-8")
    runpy.run_path(str(script))
    passed = report(item)
    passed.import_time_ms, passed.peak_memory_mb = 12.345, 6.789
    args = (
        "use HTTP",
        PROFILE,
        item,
        [report(SECOND, license_ok=False), passed],
        "explain migration",
    )
    body = drafter.draft_rfc(*args)
    assert body == drafter.draft_rfc(*args)
    for value in (
        "use HTTP",
        PROFILE.repo_url,
        item.package_name,
        "fit",
        "0.75",
        "12.345",
        "6.789",
        SECOND.repo_full_name,
        "explain migration",
        "rollback",
        "```python",
    ):
        assert value.lower() in body.lower()


def test_github_publisher(tmp_path):
    with pytest.raises(RuntimeError, match="token|TOKEN"):
        GitHubIssuePublisher()
    dry = GitHubIssuePublisher(dry_run=True, outbox_dir=tmp_path)
    args = ("https://github.com/example/app", "RFC: Adopt example/first", "# Adopt first")
    uri = dry.publish_rfc(*args)
    assert uri.startswith("dry-run://") and uri == dry.publish_rfc(*args)
    assert all(file.read_text(encoding="utf-8") == args[-1] for file in tmp_path.glob("*.md"))
    assert list(tmp_path.glob("*.md"))

    def handler(req):
        assert (
            req.method == "POST"
            and str(req.url) == "https://api.github.com/repos/example/app/issues"
        )
        assert req.headers["Authorization"] == "Bearer test-token"
        assert json.loads(req.content) == {
            "title": args[1],
            "body": args[2],
            "labels": ["radar-rfc"],
        }
        return httpx.Response(201, json={"html_url": ISSUE})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        assert GitHubIssuePublisher("test-token", client=http).publish_rfc(*args) == ISSUE


@pytest.fixture
def deps():
    return AgentDependencies(
        FakeRepoProfiler(),
        FakeRecSysClient([FIRST]),
        FakeSandboxRunner([report(FIRST)]),
        FakeRFCDrafter(),
        FakeGitHubPublisher(),
    )


@pytest.mark.parametrize("revise", [False, True])
def test_durable_approval(tmp_path, deps, revise):
    db = tmp_path / "data" / "runs.db"
    with TestClient(api.create_agent_app(deps, db)) as client:
        assert client.get("/v1/health").json() == {"status": "ok", "checkpointer": "sqlite"}
        preflight = client.options(
            "/v1/runs",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
        )
        assert preflight.headers["access-control-allow-origin"] == "http://localhost:3000"
        started = client.post("/v1/runs", json=INPUT)
        started.raise_for_status()
        paused = started.json()
        assert paused["status"] == "interrupted"
        assert paused["interrupt_payload"]["candidate"] == FIRST.model_dump()
    path = "/v1/runs/" + paused["run_id"]
    with TestClient(api.create_agent_app(deps, db)) as client:
        assert client.get(path).json() == paused
        assert client.get("/v1/runs/missing").status_code == 404
        assert (
            client.post("/v1/runs/missing/decision", json={"action": "approve"}).status_code == 404
        )
        if revise:
            revised = client.post(
                path + "/decision", json={"action": "revise", "feedback": "add detail"}
            ).json()
            assert revised["status"] == "interrupted" and "add detail" in revised["rfc_markdown"]
            _, _, candidate, reports, _ = deps.drafter.drafts[-1]
            assert isinstance(candidate, CandidateItem) and isinstance(reports[0], SandboxReport)
        final = client.post(path + "/decision", json={"action": "approve"}).json()
        assert final["status"] == "completed" and final["github_issue_url"] == ISSUE
        assert final["interrupt_payload"] is None and client.get(path).json() == final
        assert client.post(path + "/decision", json={"action": "approve"}).status_code == 409
        assert len(deps.github.calls) == 1


@pytest.mark.parametrize("outcome", ["interrupted", "failed", "error"])
def test_sse(tmp_path, deps, outcome):
    if outcome == "error":
        deps.profiler.profile = Mock(side_effect=RuntimeError("unreadable manifest"))
    request = {**INPUT, "max_attempts": 0 if outcome == "failed" else 3}
    with TestClient(api.create_agent_app(deps, tmp_path / "sse.db")) as client:
        response = client.post("/v1/runs/stream", json=request)
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = [frame.splitlines() for frame in response.text.strip().split("\n\n")]
        events = [
            (e.removeprefix("event: "), json.loads(d.removeprefix("data: "))) for e, d in frames
        ]
        name, state = events[-1]
        assert name == {"interrupted": "interrupt", "failed": "complete", "error": "error"}[outcome]
        loaded = client.get("/v1/runs/" + state["run_id"]).json()
        assert state["status"] == loaded["status"] == ("failed" if outcome == "error" else outcome)
        if outcome == "interrupted":
            assert events[-1][1] == loaded
            assert [data["node"] for kind, data in events if kind == "node_update"] == [
                "profile_target_repo",
                "query_recsys",
                "sandbox_validate",
                "critic_router",
                "draft_rfc",
            ]


@pytest.mark.parametrize("mode", ["llm", "template"])
def test_cli(monkeypatch, mode):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://provider.test")
    monkeypatch.setenv("RADAR_LLM_MODEL", "test-model")
    serve, factory = Mock(), Mock()
    monkeypatch.setattr(api.uvicorn, "run", serve)
    monkeypatch.setattr(api, "create_agent_app", factory)
    api.main(
        [
            "--recsys-url",
            "http://rank.test",
            "--port",
            "8111",
            "--drafter-mode",
            mode,
            "--github-dry-run",
        ]
    )
    assert isinstance(
        factory.call_args.args[0].drafter,
        LangChainRFCDrafter if mode == "llm" else TemplateRFCDrafter,
    )
    assert serve.call_args.kwargs["port"] == 8111
