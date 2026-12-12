import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from services.agent.graph import build_radar_rfc_graph
from services.agent.ports import AgentDependencies
from shared.schemas import (
    ApprovalDecision,
    CandidateItem,
    FeedbackEvent,
    RecommendRequest,
    RecommendResponse,
    SandboxReport,
    TargetRepoProfile,
)

PROFILE = TargetRepoProfile(repo_url="https://github.com/example/app", dependencies=["httpx"])
PROMPT = "Recommend a validation library"
USER = "reviewer"
REQUEST_ID = "recommendation-1"
ISSUE = "https://github.com/example/app/issues/42"
CONFIG = {"configurable": {"thread_id": "trajectory"}}
INPUT = {"prompt": PROMPT, "target_repo_url": PROFILE.repo_url, "user_id": USER}


def candidate(name):
    return CandidateItem(
        repo_full_name=f"example/{name}",
        package_name=name,
        recsys_score=1.0,
        final_score=1.0,
        source_url=f"https://github.com/example/{name}",
    )


FIRST, SECOND, THIRD, FOURTH = map(candidate, ["first", "second", "third", "fourth"])


def report(item, *, license_ok=True, dependency_conflict=False, smoke_test_passed=True):
    return SandboxReport(
        repo_full_name=item.repo_full_name,
        package_name=item.package_name,
        license_ok=license_ok,
        dependency_conflict=dependency_conflict,
        smoke_test_passed=smoke_test_passed,
        exit_code=0 if smoke_test_passed else 1,
    )


class FakeRepoProfiler:
    def __init__(self):
        self.calls = []

    def profile(self, repo_url, prompt):
        self.calls.append((repo_url, prompt))
        return PROFILE


class FakeRecSysClient:
    def __init__(self, items):
        self.response = RecommendResponse(
            request_id=REQUEST_ID, model_version="v1", candidates=items
        )
        self.requests = []
        self.feedback = []

    def recommend(self, request: RecommendRequest):
        self.requests.append(request)
        return self.response

    def send_feedback(self, event: FeedbackEvent):
        self.feedback.append(event)


class FakeSandboxRunner:
    def __init__(self, reports):
        self.reports = {r.repo_full_name: r for r in reports}
        self.calls = []

    def validate(self, profile, candidate, smoke_script):
        self.calls.append((profile, candidate, smoke_script))
        return self.reports[candidate.repo_full_name]


class FakeRFCDrafter:
    def __init__(self):
        self.smoke_calls = []
        self.drafts = []

    def generate_smoke_script(self, profile, candidate):
        self.smoke_calls.append((profile, candidate))
        return f"import {candidate.package_name}"

    def draft_rfc(self, prompt, profile, candidate, reports, revision_feedback=None):
        self.drafts.append((prompt, profile, candidate, list(reports), revision_feedback))
        return f"# Adopt {candidate.package_name}\n{revision_feedback or 'Initial proposal'}"


class FakeGitHubPublisher:
    def __init__(self):
        self.calls = []

    def publish_rfc(self, repo_url, title, body):
        self.calls.append((repo_url, title, body))
        return ISSUE


def pipeline(items, reports):
    deps = AgentDependencies(
        profiler=FakeRepoProfiler(),
        recsys=FakeRecSysClient(items),
        sandbox=FakeSandboxRunner(reports),
        drafter=FakeRFCDrafter(),
        github=FakeGitHubPublisher(),
    )
    return build_radar_rfc_graph(deps, checkpointer=InMemorySaver()), deps


def events(deps):
    return [
        (e.request_id, e.user_id, e.repo_full_name, e.action, e.reward)
        for e in deps.recsys.feedback
    ]


def test_pause_at_approval_gate():
    passed = report(FIRST)
    graph, deps = pipeline([FIRST], [passed])
    state = graph.invoke(INPUT, CONFIG)

    assert graph.get_state(CONFIG).next == ("approval_gate",)
    (pause,) = state["__interrupt__"]
    assert pause.response_schema == ApprovalDecision.model_json_schema()
    assert json.loads(json.dumps(pause.value)) == {
        "candidate": FIRST.model_dump(mode="json"),
        "rfc_markdown": "# Adopt first\nInitial proposal",
        "sandbox_reports": [passed.model_dump(mode="json")],
    }
    assert state["approval_status"] == "pending"
    assert state["recsys_request_id"] == REQUEST_ID
    assert deps.profiler.calls == [(PROFILE.repo_url, PROMPT)]
    assert deps.recsys.requests == [
        RecommendRequest(prompt=PROMPT, repo_profile=PROFILE, user_id=USER)
    ]
    assert deps.drafter.smoke_calls == [(PROFILE, FIRST)]
    assert deps.sandbox.calls == [(PROFILE, FIRST, "import first")]
    assert deps.drafter.drafts == [(PROMPT, PROFILE, FIRST, [passed], None)]
    assert deps.github.calls == []
    assert events(deps) == []


def test_approve_publishes_once():
    graph, deps = pipeline([FIRST], [report(FIRST)])
    paused = graph.invoke(INPUT, CONFIG)
    state = graph.invoke(Command(resume={"action": "approve", "feedback": "Ship it"}), CONFIG)

    assert graph.get_state(CONFIG).next == ()
    assert state["approval_status"] == "approved"
    assert state["github_issue_url"] == ISSUE
    ((repo_url, title, body),) = deps.github.calls
    assert repo_url == PROFILE.repo_url and title and body == paused["rfc_markdown"]
    assert events(deps) == [(REQUEST_ID, USER, FIRST.repo_full_name, "approve", 1.0)]


def test_retry_after_feedback_failure_reuses_published_issue(monkeypatch):
    graph, deps = pipeline([FIRST], [report(FIRST)])
    graph.invoke(INPUT, CONFIG)
    send_feedback = deps.recsys.send_feedback

    def unavailable(event):
        raise ConnectionError("RecSys unavailable")

    monkeypatch.setattr(deps.recsys, "send_feedback", unavailable)
    with pytest.raises(ConnectionError, match="RecSys unavailable"):
        graph.invoke(Command(resume={"action": "approve"}), CONFIG)
    assert len(deps.github.calls) == 1

    monkeypatch.setattr(deps.recsys, "send_feedback", send_feedback)
    final = graph.invoke(None, CONFIG)
    assert final["github_issue_url"] == ISSUE
    assert len(deps.github.calls) == 1
    assert events(deps) == [(REQUEST_ID, USER, FIRST.repo_full_name, "approve", 1.0)]


def test_new_request_on_finished_thread_has_fresh_state():
    graph, deps = pipeline([FIRST], [report(FIRST)])
    graph.invoke(INPUT, CONFIG)
    graph.invoke(Command(resume={"action": "approve"}), CONFIG)
    state = graph.invoke(INPUT, CONFIG)
    assert state["attempts"] == 1
    assert state["sandbox_reports"] == [report(FIRST)]
    assert state["github_issue_url"] is None
    assert len(deps.github.calls) == 1


@pytest.mark.parametrize(
    "failure",
    [
        report(FIRST, dependency_conflict=True),
        report(FIRST, smoke_test_passed=False).model_copy(
            update={"exit_code": 124, "raw_logs": "[resolve] Sandbox timeout (7s)"}
        ),
    ],
    ids=["conflict", "uv-timeout"],
)
def test_critic_recovers_with_next_candidate(failure):
    reports = [failure, report(SECOND)]
    graph, deps = pipeline([FIRST, SECOND], reports)
    state = graph.invoke(INPUT, CONFIG)

    assert graph.get_state(CONFIG).next == ("approval_gate",)
    assert state["active_candidate_idx"] == 1 and state["attempts"] == 2
    assert state["sandbox_reports"] == reports
    assert state["__interrupt__"][0].value["candidate"] == SECOND.model_dump(mode="json")
    assert deps.drafter.drafts == [(PROMPT, PROFILE, SECOND, reports, None)]
    assert events(deps) == [(REQUEST_ID, USER, FIRST.repo_full_name, "sandbox_fail", -1.0)]
    assert deps.github.calls == []


@pytest.mark.parametrize(
    ("items", "options", "limit"),
    [
        ([FIRST, SECOND, THIRD, FOURTH], {}, 3),
        ([FIRST, SECOND, THIRD], {"max_attempts": 2}, 2),
        ([FIRST], {}, 1),
        ([], {}, 0),
        ([FIRST], {"max_attempts": 0}, 0),
    ],
    ids=["default-limit", "custom-limit", "candidates-exhausted", "no-candidates", "zero-budget"],
)
def test_bounded_retries(items, options, limit):
    reports = [
        report(FIRST, dependency_conflict=True),
        report(SECOND, license_ok=False),
        report(THIRD, smoke_test_passed=False),
    ]
    graph, deps = pipeline(items, reports)
    state = graph.invoke({**INPUT, **options}, CONFIG)

    assert graph.get_state(CONFIG).next == ()
    assert state["approval_status"] == "failed" and state["attempts"] == limit
    assert state["recsys_request_id"] == REQUEST_ID and state["ranked_candidates"] == items
    assert state["sandbox_reports"] == reports[:limit]
    assert len(deps.sandbox.calls) == len(deps.drafter.smoke_calls) == limit
    assert events(deps) == [
        (REQUEST_ID, USER, i.repo_full_name, "sandbox_fail", -1.0) for i in items[:limit]
    ]
    assert deps.drafter.drafts == []
    assert deps.github.calls == []


def test_revise_pauses_again_and_publishes_updated_draft():
    passed = report(FIRST)
    graph, deps = pipeline([FIRST], [passed])
    initial = graph.invoke(INPUT, CONFIG)
    feedback = "Add rollback plan"
    revised = graph.invoke(Command(resume={"action": "revise", "feedback": feedback}), CONFIG)

    assert graph.get_state(CONFIG).next == ("approval_gate",)
    assert revised["approval_status"] == "revise"
    new_body = revised["__interrupt__"][0].value["rfc_markdown"]
    assert feedback in new_body and new_body != initial["rfc_markdown"]
    assert deps.drafter.drafts == [(PROMPT, PROFILE, FIRST, [passed], f) for f in (None, feedback)]
    assert revised["attempts"] == 1 and len(deps.sandbox.calls) == 1
    assert deps.github.calls == []
    assert events(deps) == []

    final = graph.invoke(Command(resume={"action": "approve"}), CONFIG)
    assert final["github_issue_url"] == ISSUE
    assert [body for _, _, body in deps.github.calls] == [new_body]
    assert events(deps) == [(REQUEST_ID, USER, FIRST.repo_full_name, "approve", 1.0)]


def test_reject_records_reason_without_publishing():
    graph, deps = pipeline([FIRST], [report(FIRST)])
    graph.invoke(INPUT, CONFIG)
    state = graph.invoke(Command(resume={"action": "reject", "feedback": "Too heavy"}), CONFIG)

    assert graph.get_state(CONFIG).next == ()
    assert state["approval_status"] == "rejected"
    assert state["revision_feedback"] == "Too heavy"
    assert deps.github.calls == []
    assert events(deps) == [(REQUEST_ID, USER, FIRST.repo_full_name, "reject", -1.0)]
    assert deps.recsys.feedback[0].reason == "Too heavy"
