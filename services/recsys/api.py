"""HTTP serving, online feedback, and shadow evaluation for the two-stage recommender."""

import argparse
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from scipy.stats import kendalltau
from starlette.middleware.base import RequestResponseEndpoint

from services.recsys.bandit import LinUCBBandit
from services.recsys.features import FEATURE_NAMES
from services.recsys.metrics_prom import RecSysMetrics
from services.recsys.ranker import TwoStageRecommender
from services.recsys.store import TelemetryStore
from shared.schemas import CandidateItem, FeedbackEvent, RecommendRequest, RecommendResponse

logger = logging.getLogger(__name__)


class ServingRanker:
    def __init__(self, directory: Path):
        self.model = TwoStageRecommender.load(directory)
        self.version = self.model.model_version
        self.lock = Lock()

    def score(
        self, request: RecommendRequest, policy: LinUCBBandit, fail_counts: dict[str, int]
    ) -> tuple[list[CandidateItem], np.ndarray, float]:
        start = perf_counter()
        with self.lock:
            items, X = self.model.rank_candidates_for_request(request)
        for item, bonus in zip(items, policy.score_batch(X), strict=True):
            item.bandit_bonus = float(bonus)
            penalty = 2.0 * min(fail_counts.get(item.repo_full_name, 0), 3)
            item.final_score = item.recsys_score + item.bandit_bonus - penalty
        order = sorted(range(len(items)), key=lambda i: -items[i].final_score)[: request.top_k]
        return [items[i] for i in order], X[order], (perf_counter() - start) * 1000


def ranking_agreement(champion: list[str], challenger: list[str]) -> tuple[float, float]:
    """Tau-b on the union (missing items tied last), and Jaccard on the first five."""
    left = {name: i for i, name in enumerate(champion)}
    right = {name: i for i, name in enumerate(challenger)}
    names = left.keys() | right.keys()
    if champion == challenger:
        tau = 1.0  # Includes identical empty and singleton results.
    elif not left or not right:
        tau = 0.0  # One ranking supplies no pairwise information.
    else:
        tau = float(
            kendalltau(
                [left.get(name, len(left)) for name in names],
                [right.get(name, len(right)) for name in names],
            ).statistic
        )
    a, b = set(champion[:5]), set(challenger[:5])
    return tau, len(a & b) / len(a | b) if a or b else 1.0


def create_app(
    champion_dir: Path,
    challenger_dir: Path | None = None,
    db_path: Path = Path("data/recsys_service.db"),
    bandit_alpha: float = 0.25,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    champion: ServingRanker
    challenger: ServingRanker | None = None
    store: TelemetryStore

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal champion, challenger, store
        if not (champion_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing champion manifest in {champion_dir}")
        champion = ServingRanker(champion_dir)
        challenger = (
            ServingRanker(challenger_dir)
            if challenger_dir is not None and challenger_dir.exists()
            else None
        )
        store = TelemetryStore(db_path, LinUCBBandit(len(FEATURE_NAMES), bandit_alpha))
        yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins
        if cors_origins is not None
        else ["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    metrics = RecSysMetrics()

    @app.middleware("http")
    async def measure_request(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method != "POST" or request.url.path != "/v1/recommend":
            return await call_next(request)
        status = 500
        with metrics.latency.time():
            try:
                response = await call_next(request)
                status = response.status_code
                return response
            finally:
                metrics.requests.labels(str(status)).inc()

    @app.get("/metrics", response_class=Response)
    def scrape() -> Response:
        return Response(
            generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "champion_version": champion.version,
            "challenger_version": challenger.version if challenger else None,
            "bandit_updates": store.policy().update_count,
        }

    def shadow(
        rank: ServingRanker,
        request: RecommendRequest,
        policy: LinUCBBandit,
        fail_counts: dict[str, int],
        served: RecommendResponse,
        champion_ms: float,
    ) -> None:
        try:
            with metrics.shadow_latency.time():
                items, _, challenger_ms = rank.score(request, policy, fail_counts)
            tau, overlap = ranking_agreement(
                [c.repo_full_name for c in served.candidates], [c.repo_full_name for c in items]
            )
            store.record_shadow(
                served.request_id,
                served.model_version,
                rank.version,
                tau,
                overlap,
                champion_ms,
                challenger_ms,
            )
            metrics.agreement.set(tau)
        except Exception:
            logger.exception("Shadow scoring failed for request %s", served.request_id)

    @app.post("/v1/recommend")
    def recommend(request: RecommendRequest, background: BackgroundTasks) -> RecommendResponse:
        policy, fail_counts = store.serving_feedback()
        items, X, champion_ms = champion.score(request, policy, fail_counts)
        served = RecommendResponse(
            request_id=uuid4().hex, model_version=champion.version, candidates=items
        )
        store.record_served(served.request_id, items, X)
        if challenger is not None:
            background.add_task(
                shadow, challenger, request, policy, fail_counts, served, champion_ms
            )
        return served

    @app.post("/v1/feedback")
    def feedback(event: FeedbackEvent) -> dict[str, Any]:
        result = store.apply_feedback(event)
        if result is None:
            raise HTTPException(status_code=404, detail="Unknown served request/candidate pair")
        updates, bonus = result
        metrics.feedback.labels(event.action).inc()
        metrics.updates.inc()
        return {"status": "updated", "bandit_updates": updates, "new_bandit_bonus": bonus}

    @app.get("/v1/telemetry")
    def telemetry() -> dict[str, Any]:
        return {
            "champion_version": champion.version,
            "challenger_version": challenger.version if challenger else None,
            "bandit_updates": store.policy().update_count,
            "recent_shadow_logs": store.recent_shadow_logs(),
            "recent_feedback": store.recent_feedback(),
            "counts": store.counts(),
        }

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion-dir", type=Path, required=True)
    parser.add_argument("--challenger-dir", type=Path)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)
    uvicorn.run(create_app(args.champion_dir, args.challenger_dir), port=args.port)


if __name__ == "__main__":
    main()
