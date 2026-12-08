from operator import add
from typing import Annotated, Literal, NotRequired, TypedDict

from shared.schemas import CandidateItem, SandboxReport, TargetRepoProfile


class RadarRFCInput(TypedDict):
    prompt: str
    target_repo_url: str
    user_id: str
    max_attempts: NotRequired[int]


class RadarRFCState(RadarRFCInput):
    repo_profile: TargetRepoProfile | None
    recsys_request_id: str | None
    ranked_candidates: list[CandidateItem]
    active_candidate_idx: int
    attempts: int
    sandbox_reports: Annotated[list[SandboxReport], add]
    rfc_markdown: str | None
    revision_feedback: str | None
    approval_status: Literal["pending", "approved", "rejected", "revise", "failed"]
    github_issue_url: str | None
