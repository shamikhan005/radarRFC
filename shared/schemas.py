from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class TargetRepoProfile(BaseModel):
    repo_url: str
    python_version: str = "3.12"
    dependencies: list[str] = Field(default_factory=list)
    allowed_licenses: list[str] = Field(
        default_factory=lambda: ["MIT", "Apache-2.0", "BSD-3-Clause"]
    )


class FeatureAttribution(BaseModel):
    feature: str
    contribution: float


class CandidateItem(BaseModel):
    repo_full_name: str
    package_name: str
    license: str | None = None
    description: str = ""
    recsys_score: float
    bandit_bonus: float = 0.0
    final_score: float
    attributions: list[FeatureAttribution] = Field(default_factory=list)
    source_url: str


class RecommendRequest(BaseModel):
    prompt: str
    repo_profile: TargetRepoProfile
    top_k: int = Field(default=5, ge=1, le=20)
    user_id: str = "default"


class RecommendResponse(BaseModel):
    request_id: str
    model_version: str
    candidates: list[CandidateItem]


class SandboxReport(BaseModel):
    repo_full_name: str
    package_name: str
    license_ok: bool
    dependency_conflict: bool
    conflict_log: str | None = None
    import_time_ms: float | None = None
    peak_memory_mb: float | None = None
    smoke_test_passed: bool
    exit_code: int
    raw_logs: str = ""


class ApprovalDecision(BaseModel):
    action: Literal["approve", "revise", "reject"]
    feedback: str = ""


class FeedbackEvent(BaseModel):
    request_id: str
    repo_full_name: str
    user_id: str = "default"
    action: Literal["approve", "revise", "reject", "sandbox_fail"]
    reward: float = Field(ge=-1.0, le=1.0)
    reason: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
