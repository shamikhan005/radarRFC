from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ValidationError

from shared.schemas import (
    ApprovalDecision,
    CandidateItem,
    FeatureAttribution,
    FeedbackEvent,
    RecommendRequest,
    RecommendResponse,
    SandboxReport,
    TargetRepoProfile,
)

PROFILE = TargetRepoProfile(repo_url="https://github.com/example/project")
ATTRIBUTION = FeatureAttribution(feature="license_match", contribution=0.25)
CANDIDATE = CandidateItem(
    repo_full_name="pydantic/pydantic",
    package_name="pydantic",
    license="MIT",
    recsys_score=0.75,
    final_score=0.75,
    attributions=[ATTRIBUTION],
    source_url="https://github.com/pydantic/pydantic",
)
CREATED_AT = datetime(2025, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    "model",
    [
        PROFILE,
        ATTRIBUTION,
        CANDIDATE,
        RecommendRequest(prompt="Validate input", repo_profile=PROFILE),
        RecommendResponse(request_id="r1", model_version="v1", candidates=[CANDIDATE]),
        SandboxReport(
            repo_full_name=CANDIDATE.repo_full_name,
            package_name=CANDIDATE.package_name,
            license_ok=True,
            dependency_conflict=False,
            import_time_ms=10.5,
            peak_memory_mb=16.0,
            smoke_test_passed=True,
            exit_code=0,
        ),
        ApprovalDecision(action="approve", feedback="Checks passed"),
        FeedbackEvent(
            request_id="r1",
            repo_full_name=CANDIDATE.repo_full_name,
            action="approve",
            reward=1.0,
            created_at=CREATED_AT,
        ),
    ],
    ids=lambda model: type(model).__name__,
)
def test_json_round_trip(model: BaseModel) -> None:
    assert type(model).model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize("top_k", [0, 21])
def test_request_rejects_out_of_range_top_k(top_k: int) -> None:
    with pytest.raises(ValidationError) as exc:
        RecommendRequest(prompt="Validate input", repo_profile=PROFILE, top_k=top_k)
    assert [error["loc"] for error in exc.value.errors()] == [("top_k",)]


@pytest.mark.parametrize("reward", [-1.5, 1.5])
def test_feedback_rejects_out_of_range_reward(reward: float) -> None:
    with pytest.raises(ValidationError) as exc:
        FeedbackEvent(
            request_id="r1",
            repo_full_name=CANDIDATE.repo_full_name,
            action="revise",
            reward=reward,
            created_at=CREATED_AT,
        )
    assert [error["loc"] for error in exc.value.errors()] == [("reward",)]


def test_approval_rejects_invalid_action() -> None:
    with pytest.raises(ValidationError) as exc:
        ApprovalDecision.model_validate({"action": "sandbox_fail"})
    assert [error["loc"] for error in exc.value.errors()] == [("action",)]
