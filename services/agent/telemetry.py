"""Per-app Prometheus collectors and durable, per-run LangGraph node spans."""

import logging
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import import_module
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.errors import GraphInterrupt
from langgraph.types import Command
from prometheus_client import CollectorRegistry, Counter, Histogram

from services.agent.api_models import NodeSpan
from shared.schemas import SandboxReport


def build_langfuse_callbacks(env: Mapping[str, str]) -> list[BaseCallbackHandler]:
    public = env.get("LANGFUSE_PUBLIC_KEY")
    secret = env.get("LANGFUSE_SECRET_KEY")
    if not public or not secret:
        return []
    try:
        sdk = import_module("langfuse")
        integration = import_module("langfuse.langchain")
    except ImportError:
        logging.getLogger(__name__).warning("Optional Langfuse LangChain integration unavailable")
        return []
    sdk.Langfuse(public_key=public, secret_key=secret, base_url=env.get("LANGFUSE_HOST"))
    return [integration.CallbackHandler(public_key=public)]


class AgentMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.runs = Counter(
            "agent_runs_total",
            "Runs reaching each status (the first interrupt and final outcome).",
            ["status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "agent_node_latency_seconds",
            "Active execution time per graph node.",
            ["node"],
            registry=self.registry,
        )
        self.sandbox = Counter(
            "agent_sandbox_checks_total",
            "Sandbox reports by outcome.",
            ["outcome"],
            registry=self.registry,
        )
        self.decisions = Counter(
            "agent_decisions_total",
            "Accepted human decisions.",
            ["action"],
            registry=self.registry,
        )


class TraceStore:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self.lock = Lock()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS agent_spans (
                id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, node TEXT NOT NULL,
                started_at TEXT NOT NULL, duration_ms REAL NOT NULL, summary TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS agent_spans_by_run ON agent_spans(run_id, id);
        """)

    def append(self, run_id: str, node: str, started_at: str, seconds: float, summary: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                """INSERT INTO agent_spans (run_id, node, started_at, duration_ms, summary)
                   VALUES (?, ?, ?, ?, ?)""",
                (run_id, node, started_at, seconds * 1000, summary),
            )

    def spans(self, run_id: str) -> list[NodeSpan]:
        with self.lock:
            cursor = self.conn.execute(
                """SELECT node, started_at, duration_ms, summary
                   FROM agent_spans WHERE run_id=? ORDER BY id""",
                (run_id,),
            )
            return [NodeSpan.model_validate(dict(row)) for row in cursor]


class NodeTrace(BaseCallbackHandler):
    """One handler per invocation. Nested LLM calls and checkpointed tasks are excluded."""

    def __init__(self, thread_id: str, traces: TraceStore, metrics: AgentMetrics):
        self.thread_id = thread_id
        self.traces = traces
        self.metrics = metrics
        self.started: dict[UUID, tuple[str, str, float]] = {}
        self.root: UUID | None = None

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        if parent_run_id is None:
            self.root = run_id
        elif parent_run_id == self.root and name and (metadata or {}).get("langgraph_node") == name:
            self.started[run_id] = (name, datetime.now(UTC).isoformat(), perf_counter())

    def finish(self, run_id: UUID, summary: str) -> None:
        span = self.started.pop(run_id, None)
        if span:
            node, start, clock = span
            seconds = perf_counter() - clock
            self.metrics.latency.labels(node).observe(seconds)
            self.traces.append(self.thread_id, node, start, seconds, summary)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id not in self.started:
            return
        node = self.started[run_id][0]
        summary = "Completed"
        if node == "sandbox_validate":
            report: SandboxReport = outputs["sandbox_reports"][-1]
            if not report.license_ok:
                outcome = "license_rejected"
            elif report.dependency_conflict:
                outcome = "dependency_conflict"
            elif not report.smoke_test_passed:
                outcome = "smoke_failed"
            else:
                outcome = "passed"
            self.metrics.sandbox.labels(outcome).inc()
            summary = f"{report.repo_full_name}: {outcome}"
        elif isinstance(outputs, Command):
            summary = f"Routed to {outputs.goto}"
        self.finish(run_id, summary)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        summary = "Awaiting decision" if isinstance(error, GraphInterrupt) else type(error).__name__
        self.finish(run_id, summary)
