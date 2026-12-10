"""Serve the synchronous RadarRFC approval graph with durable SQLite checkpoints."""

import argparse
import json
import logging
import os
import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from services.agent.adapters import (
    GitHubIssuePublisher,
    HttpRecSysClient,
    LangChainRFCDrafter,
    RepoFileProfiler,
    TemplateRFCDrafter,
    resolve_llm_config,
)
from services.agent.api_models import RunStateResponse, RunTraceResponse, StartRunRequest
from services.agent.graph import build_radar_rfc_graph
from services.agent.ports import AgentDependencies, RFCDrafter
from services.agent.sandbox import DockerSandboxRunner
from services.agent.telemetry import AgentMetrics, NodeTrace, TraceStore, build_langfuse_callbacks
from shared.schemas import (
    ApprovalDecision,
    CandidateItem,
    FeatureAttribution,
    SandboxReport,
    TargetRepoProfile,
)

logger = logging.getLogger(__name__)


def _config(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}}


def _frame(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(jsonable_encoder(data))}\n\n"


def create_agent_app(
    deps: AgentDependencies,
    checkpoint_db_path: Path = Path("data/agent_checkpoints.db"),
    cors_origins: list[str] | None = None,
) -> FastAPI:
    graph: CompiledStateGraph
    traces: TraceStore
    metrics = AgentMetrics()
    callbacks = build_langfuse_callbacks(os.environ)
    active: set[str] = set()
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal graph, traces
        checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
        serde = JsonPlusSerializer(
            allowed_msgpack_modules=[
                TargetRepoProfile,
                CandidateItem,
                FeatureAttribution,
                SandboxReport,
                ApprovalDecision,
            ]
        )
        with (
            closing(sqlite3.connect(checkpoint_db_path, check_same_thread=False)) as conn,
            closing(sqlite3.connect(checkpoint_db_path, check_same_thread=False)) as trace_conn,
        ):
            traces = TraceStore(trace_conn)
            graph = build_radar_rfc_graph(deps, SqliteSaver(conn, serde=serde))
            yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins
        if cors_origins is not None
        else ["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @contextmanager
    def reserve(run_id: str) -> Iterator[None]:
        # SqliteSaver serializes database operations. Reserve a thread across an
        # entire invocation so two decisions cannot consume the same interrupt.
        with lock:
            if run_id in active:
                raise HTTPException(409, "Run is in progress")
            active.add(run_id)
        try:
            yield
        finally:
            with lock:
                active.remove(run_id)

    def state(run_id: str) -> RunStateResponse:
        snapshot = graph.get_state(_config(run_id))
        if snapshot.created_at is None:
            raise HTTPException(404, "Unknown run")
        values = snapshot.values
        error = any(task.error for task in snapshot.tasks)
        approval = "failed" if error else values.get("approval_status", "pending")
        pause = snapshot.interrupts[0].value if snapshot.interrupts else None
        if snapshot.next and pause is None and not error:
            raise HTTPException(409, "Run has unfinished work")
        status = "interrupted" if pause is not None else "completed"
        return RunStateResponse.model_validate(
            {
                **values,
                "run_id": run_id,
                "status": "failed" if approval == "failed" else status,
                "approval_status": approval,
                "interrupt_payload": pause,
            }
        )

    def invoke(run_id: str, request: StartRunRequest | ApprovalDecision) -> RunStateResponse:
        with reserve(run_id):
            graph_input: Command | dict[str, object]
            if isinstance(request, ApprovalDecision):
                if state(run_id).status != "interrupted":
                    raise HTTPException(409, "Run is not waiting for approval")
                graph_input = Command(resume=request)
                metrics.decisions.labels(request.action).inc()
            else:
                graph_input = request.model_dump()
            try:
                graph.invoke(graph_input, config=trace_config(run_id))
            except Exception:
                metrics.runs.labels("failed").inc()
                logger.exception("Agent invocation failed for run %s", run_id)
                failed = state(run_id)
                if failed.status == "failed":
                    return failed
                raise
            result = state(run_id)
            if isinstance(request, StartRunRequest) or result.status != "interrupted":
                metrics.runs.labels(result.status).inc()
            return result

    def trace_config(run_id: str) -> RunnableConfig:
        return {
            **_config(run_id),
            "callbacks": [NodeTrace(run_id, traces, metrics), *callbacks],
        }

    @app.get("/metrics", response_class=Response)
    def scrape() -> Response:
        return Response(
            generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    @app.get("/v1/runs/{run_id}/trace")
    def trace(run_id: str) -> RunTraceResponse:
        if graph.get_state(_config(run_id)).created_at is None:
            raise HTTPException(404, "Unknown run")
        return RunTraceResponse(run_id=run_id, spans=traces.spans(run_id))

    @app.get("/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "checkpointer": "sqlite"}

    @app.post("/v1/runs")
    def start(request: StartRunRequest) -> RunStateResponse:
        return invoke(str(uuid4()), request)

    @app.post("/v1/runs/stream")
    def stream(request: StartRunRequest) -> StreamingResponse:
        run_id = str(uuid4())

        def frames() -> Iterator[str]:
            with reserve(run_id):
                try:
                    for chunk in graph.stream(
                        request.model_dump(), config=trace_config(run_id), stream_mode="updates"
                    ):
                        for node, update in chunk.items():
                            if node != "__interrupt__":
                                yield _frame(
                                    "node_update",
                                    {"run_id": run_id, "node": node, "update": update},
                                )
                    final = state(run_id)
                    event = "interrupt" if final.status == "interrupted" else "complete"
                except Exception as exc:
                    metrics.runs.labels("failed").inc()
                    logger.exception("Agent stream failed for run %s", run_id)
                    try:
                        final = state(run_id)
                    except (HTTPException, sqlite3.Error):
                        # A storage failure can precede the very first checkpoint.
                        final = RunStateResponse(
                            run_id=run_id, status="failed", approval_status="failed"
                        )
                    terminal = _frame("error", {**final.model_dump(), "error": str(exc)})
                else:
                    metrics.runs.labels(final.status).inc()
                    terminal = _frame(event, final)
            yield terminal

        return StreamingResponse(
            frames(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str) -> RunStateResponse:
        return state(run_id)

    @app.post("/v1/runs/{run_id}/decision")
    def decide(run_id: str, decision: ApprovalDecision) -> RunStateResponse:
        return invoke(run_id, decision)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recsys-url", default="http://127.0.0.1:8001")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--drafter-mode", choices=["llm", "template"], default="llm")
    parser.add_argument("--github-dry-run", action="store_true")
    args = parser.parse_args(argv)
    drafter: RFCDrafter
    if args.drafter_mode == "llm":
        key, url, model = resolve_llm_config()
        drafter = LangChainRFCDrafter(model=model, api_key=key, base_url=url)
    else:
        drafter = TemplateRFCDrafter()
    token = os.environ.get("GITHUB_TOKEN")
    with httpx.Client() as client:
        deps = AgentDependencies(
            profiler=RepoFileProfiler(token, client),
            recsys=HttpRecSysClient(args.recsys_url, client),
            sandbox=DockerSandboxRunner(),
            drafter=drafter,
            github=GitHubIssuePublisher(token, dry_run=args.github_dry_run, client=client),
        )
        uvicorn.run(create_agent_app(deps), port=args.port)


if __name__ == "__main__":
    main()
