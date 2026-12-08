from typing import Literal

from langgraph.func import task
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command, Overwrite, interrupt

from services.agent.ports import AgentDependencies
from services.agent.state import RadarRFCInput, RadarRFCState
from shared.schemas import ApprovalDecision, FeedbackEvent, RecommendRequest


def build_radar_rfc_graph(
    deps: AgentDependencies, checkpointer: Checkpointer = None
) -> CompiledStateGraph:
    def profile_target_repo(state: RadarRFCInput) -> dict[str, object]:
        profile = deps.profiler.profile(state["target_repo_url"], state["prompt"])
        return {
            "repo_profile": profile,
            "recsys_request_id": None,
            "ranked_candidates": [],
            "active_candidate_idx": 0,
            "attempts": 0,
            "max_attempts": state.get("max_attempts", 3),
            "sandbox_reports": Overwrite([]),
            "rfc_markdown": None,
            "revision_feedback": None,
            "approval_status": "pending",
            "github_issue_url": None,
        }

    def query_recsys(state: RadarRFCState) -> Command[Literal["sandbox_validate", "__end__"]]:
        profile = state["repo_profile"]
        assert profile is not None
        response = deps.recsys.recommend(
            RecommendRequest(prompt=state["prompt"], repo_profile=profile, user_id=state["user_id"])
        )
        update = {
            "recsys_request_id": response.request_id,
            "ranked_candidates": response.candidates,
        }
        if not response.candidates or state["max_attempts"] <= 0:
            return Command(update={**update, "approval_status": "failed"}, goto="__end__")
        return Command(update=update, goto="sandbox_validate")

    def sandbox_validate(state: RadarRFCState) -> dict[str, object]:
        profile = state["repo_profile"]
        assert profile is not None
        candidate = state["ranked_candidates"][state["active_candidate_idx"]]
        script = deps.drafter.generate_smoke_script(profile, candidate)
        report = deps.sandbox.validate(profile, candidate, script)
        return {"sandbox_reports": [report], "attempts": state["attempts"] + 1}

    def send_feedback(
        state: RadarRFCState,
        action: Literal["sandbox_fail", "approve", "reject"],
        reward: float,
        reason: str = "",
    ) -> None:
        request_id = state["recsys_request_id"]
        assert request_id is not None
        candidate = state["ranked_candidates"][state["active_candidate_idx"]]
        deps.recsys.send_feedback(
            FeedbackEvent(
                request_id=request_id,
                user_id=state["user_id"],
                repo_full_name=candidate.repo_full_name,
                action=action,
                reward=reward,
                reason=reason,
            )
        )

    def critic_router(
        state: RadarRFCState,
    ) -> Command[Literal["draft_rfc", "sandbox_validate", "__end__"]]:
        report = state["sandbox_reports"][-1]
        if report.license_ok and not report.dependency_conflict and report.smoke_test_passed:
            return Command(goto="draft_rfc")

        send_feedback(state, "sandbox_fail", -1.0)
        next_idx = state["active_candidate_idx"] + 1
        if state["attempts"] < state["max_attempts"] and next_idx < len(state["ranked_candidates"]):
            return Command(update={"active_candidate_idx": next_idx}, goto="sandbox_validate")
        return Command(update={"approval_status": "failed"}, goto="__end__")

    def draft_rfc(state: RadarRFCState) -> dict[str, str]:
        profile = state["repo_profile"]
        assert profile is not None
        markdown = deps.drafter.draft_rfc(
            state["prompt"],
            profile,
            state["ranked_candidates"][state["active_candidate_idx"]],
            state["sandbox_reports"],
            revision_feedback=state["revision_feedback"],
        )
        return {"rfc_markdown": markdown}

    def approval_gate(
        state: RadarRFCState,
    ) -> Command[Literal["execute_github_rfc", "draft_rfc", "record_rejection"]]:
        candidate = state["ranked_candidates"][state["active_candidate_idx"]]
        payload = {
            "rfc_markdown": state["rfc_markdown"],
            "candidate": candidate.model_dump(mode="json"),
            "sandbox_reports": [r.model_dump(mode="json") for r in state["sandbox_reports"]],
        }
        decision = interrupt(payload, response_schema=ApprovalDecision)
        if decision.action == "approve":
            return Command(update={"approval_status": "approved"}, goto="execute_github_rfc")
        if decision.action == "revise":
            return Command(
                update={"approval_status": "revise", "revision_feedback": decision.feedback},
                goto="draft_rfc",
            )
        return Command(
            update={"approval_status": "rejected", "revision_feedback": decision.feedback},
            goto="record_rejection",
        )

    # Checkpoint the issue URL before sending feedback so a feedback retry can reuse it.
    publish_rfc = task(deps.github.publish_rfc)

    def execute_github_rfc(state: RadarRFCState) -> dict[str, str]:
        body = state["rfc_markdown"]
        assert body is not None
        candidate = state["ranked_candidates"][state["active_candidate_idx"]]
        url = publish_rfc(
            state["target_repo_url"], f"RFC: Adopt {candidate.repo_full_name}", body
        ).result()
        send_feedback(state, "approve", 1.0)
        return {"github_issue_url": url}

    def record_rejection(state: RadarRFCState) -> dict[str, object]:
        send_feedback(state, "reject", -1.0, state["revision_feedback"] or "")
        return {}

    graph = StateGraph(RadarRFCState, input_schema=RadarRFCInput)
    graph.add_node(profile_target_repo)
    graph.add_node(query_recsys)
    graph.add_node(sandbox_validate)
    graph.add_node(critic_router)
    graph.add_node(draft_rfc)
    graph.add_node(approval_gate)
    graph.add_node(execute_github_rfc)
    graph.add_node(record_rejection)
    graph.add_edge(START, "profile_target_repo")
    graph.add_edge("profile_target_repo", "query_recsys")
    graph.add_edge("sandbox_validate", "critic_router")
    graph.add_edge("draft_rfc", "approval_gate")
    graph.add_edge("execute_github_rfc", END)
    graph.add_edge("record_rejection", END)
    return graph.compile(checkpointer=checkpointer)
