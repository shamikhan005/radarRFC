from dataclasses import dataclass
from typing import Protocol

from shared.schemas import (
    CandidateItem,
    FeedbackEvent,
    RecommendRequest,
    RecommendResponse,
    SandboxReport,
    TargetRepoProfile,
)


class RepoProfiler(Protocol):
    def profile(self, repo_url: str, prompt: str) -> TargetRepoProfile: ...


class RecSysClient(Protocol):
    def recommend(self, request: RecommendRequest) -> RecommendResponse: ...

    def send_feedback(self, event: FeedbackEvent) -> None: ...


class SandboxRunner(Protocol):
    def validate(
        self, profile: TargetRepoProfile, candidate: CandidateItem, smoke_script: str
    ) -> SandboxReport: ...


class RFCDrafter(Protocol):
    def generate_smoke_script(
        self, profile: TargetRepoProfile, candidate: CandidateItem
    ) -> str: ...

    def draft_rfc(
        self,
        prompt: str,
        profile: TargetRepoProfile,
        candidate: CandidateItem,
        reports: list[SandboxReport],
        revision_feedback: str | None = None,
    ) -> str: ...


class GitHubPublisher(Protocol):
    def publish_rfc(self, repo_url: str, title: str, body: str) -> str: ...


@dataclass
class AgentDependencies:
    profiler: RepoProfiler
    recsys: RecSysClient
    sandbox: SandboxRunner
    drafter: RFCDrafter
    github: GitHubPublisher
