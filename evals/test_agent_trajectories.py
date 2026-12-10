"""Golden trajectories through the production graph, approval gate and sandbox policy."""

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from services.agent.adapters import RepoFileProfiler
from services.agent.graph import build_radar_rfc_graph
from services.agent.ports import AgentDependencies
from services.agent.sandbox import SENTINEL, DockerSandboxRunner
from tests.test_agent_graph import FakeGitHubPublisher, FakeRecSysClient, FakeRFCDrafter, candidate


@dataclass(frozen=True)
class Scenario:
    name: str
    checks: tuple[str, ...] = ("pass",)
    decisions: tuple[str, ...] = ("approve",)
    limit: int = 3
    prompt: str = "Recommend a validation library"


SCENARIOS = [
    Scenario("api", prompt="Validate an API response"),
    Scenario("etl", prompt="Validate an event stream"),
    Scenario("cli", prompt="Parse CLI arguments"),
    Scenario("web", prompt="Validate a form"),
    Scenario("sdk", prompt="Check package metadata"),
    Scenario("first-conflict", ("conflict", "pass")),
    Scenario("two-conflicts", ("conflict", "conflict", "pass")),
    Scenario("last-attempt-recovers", ("conflict", "pass"), limit=2),
    Scenario("unused-spare", ("conflict", "conflict", "pass", "pass"), limit=4),
    Scenario("gpl", ("GPL-3.0", "pass")),
    Scenario("agpl", ("AGPL-3.0", "pass")),
    Scenario("unknown-license", ("unknown", "pass")),
    Scenario("mit-only", ("Apache-2.0", "pass"), prompt="Recommend an MIT only package"),
    Scenario("nonzero-exit", ("exit", "pass")),
    Scenario("import-crash", ("import", "pass")),
    Scenario("timeout", ("timeout", "pass")),
    *(Scenario(f"exhaust-{n}", ("conflict",) * n + ("pass",), (), n) for n in (1, 2, 3)),
    Scenario("one-revision", decisions=("revise", "approve")),
    Scenario("two-revisions", decisions=("revise", "revise", "approve")),
    Scenario("reject-revision", decisions=("revise", "reject")),
    Scenario("reject-first", decisions=("reject",)),
    Scenario("reject-alternative", ("conflict", "pass"), ("reject",)),
    Scenario("empty", (), ()),
]


@pytest.mark.parametrize("case", SCENARIOS, ids=[case.name for case in SCENARIOS])
def test_trajectory(case: Scenario, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / case.name
    target.mkdir()
    (target / "requirements.txt").write_text("httpx\n", encoding="utf-8")
    candidates = []
    stages: list[tuple[int, str] | Exception] = []
    measurement = SENTINEL + '{"import_time_ms":1,"peak_memory_mb":2,'
    for i, check in enumerate(case.checks):
        item = candidate(f"{case.name}-{i}")
        item.license = "MIT"
        candidates.append(item)
        if check in {"GPL-3.0", "AGPL-3.0", "unknown", "Apache-2.0"}:
            item.license = None if check == "unknown" else check
            continue  # License preflight must short-circuit before any container starts.
        if check == "conflict":
            stages.append((1, "unsatisfiable requirements"))
            continue
        stages.extend([(0, ""), (0, "")])  # resolve and install
        if check == "timeout":
            stages.append(TimeoutError("smoke timeout"))
        elif check == "import":
            stages.append((1, measurement + '"smoke_test_passed":false,"error":"ImportError"}'))
        else:
            code = 7 if check == "exit" else 0
            stages.append((code, measurement + '"smoke_test_passed":true,"error":null}'))

    # Exercise DockerSandboxRunner's real license checks and result parsing with fake containers.
    sandbox = DockerSandboxRunner(client=Mock())
    monkeypatch.setattr(sandbox, "_run_container", Mock(side_effect=stages))
    recsys = FakeRecSysClient(candidates)
    drafter, github = FakeRFCDrafter(), FakeGitHubPublisher()
    deps = AgentDependencies(RepoFileProfiler(), recsys, sandbox, drafter, github)
    graph = build_radar_rfc_graph(deps, InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": case.name}}
    initial = {
        "prompt": case.prompt,
        "target_repo_url": str(target),
        "user_id": "reviewer",
        "max_attempts": case.limit,
    }
    state = graph.invoke(initial, config)
    expected_checks = case.checks[: case.limit]
    if "pass" in expected_checks:
        expected_checks = expected_checks[: expected_checks.index("pass") + 1]
    assert state["attempts"] == len(expected_checks) <= case.limit
    assert not github.calls
    assert [(e.repo_full_name, e.action, e.reward) for e in recsys.feedback] == [
        (item.repo_full_name, "sandbox_fail", -1.0)
        for item, check in zip(candidates, expected_checks)
        if check != "pass"
    ]
    allowed = recsys.requests[0].repo_profile.allowed_licenses
    if case.name == "mit-only":
        assert allowed == ["MIT"]
    if not case.decisions:
        assert state["approval_status"] == "failed"
        assert graph.get_state(config).next == ()
        assert not drafter.drafts and not github.calls
        return

    selected = candidates[len(expected_checks) - 1]
    assert selected.license in allowed
    last_revision = None
    for i, action in enumerate(case.decisions):
        assert graph.get_state(config).next == ("approval_gate",)
        assert state["__interrupt__"][0].value["candidate"] == selected.model_dump()
        assert state["attempts"] == len(expected_checks) <= case.limit
        assert len(drafter.drafts) == i + 1
        assert all(draft[2] == selected and draft[2].license in allowed for draft in drafter.drafts)
        assert drafter.drafts[-1][-1] == last_revision
        assert not github.calls
        feedback = f"Review round {i + 1}"
        state = graph.invoke(Command(resume={"action": action, "feedback": feedback}), config)
        if action == "revise":
            last_revision = feedback
            assert feedback in state["rfc_markdown"]
    assert graph.get_state(config).next == ()
    assert state["attempts"] <= case.limit
    action = case.decisions[-1]
    event = recsys.feedback[-1]
    assert event.repo_full_name == selected.repo_full_name
    if action == "approve":
        assert state["approval_status"] == "approved"
        assert github.calls == [
            (str(target), f"RFC: Adopt {selected.repo_full_name}", state["rfc_markdown"])
        ]
        assert (event.action, event.reward) == ("approve", 1.0)
    else:
        assert state["approval_status"] == "rejected" and not github.calls
        assert (event.action, event.reward) == ("reject", -1.0)
