from typing import Any, Literal

from pydantic import BaseModel, Field

from shared.schemas import CandidateItem, SandboxReport


class StartRunRequest(BaseModel):
    prompt: str
    target_repo_url: str
    user_id: str = "default"
    max_attempts: int = 3


class RunStateResponse(BaseModel):
    run_id: str
    status: Literal["interrupted", "completed", "failed"]
    approval_status: str
    active_candidate_idx: int = 0
    attempts: int = 0
    ranked_candidates: list[CandidateItem] = Field(default_factory=list)
    sandbox_reports: list[SandboxReport] = Field(default_factory=list)
    rfc_markdown: str | None = None
    github_issue_url: str | None = None
    interrupt_payload: dict[str, Any] | None = None
