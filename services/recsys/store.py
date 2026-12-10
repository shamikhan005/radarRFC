"""SQLite is the source of truth for feedback and the policy it trained."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from services.recsys.bandit import LinUCBBandit
from shared.schemas import CandidateItem, FeedbackEvent


class TelemetryStore:
    def __init__(self, path: Path, initial: LinUCBBandit):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS bandit_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1), snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS served_candidates (
                    request_id TEXT NOT NULL, repo_full_name TEXT NOT NULL,
                    feature_vector_json TEXT NOT NULL, recsys_score REAL NOT NULL,
                    bandit_bonus REAL NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (request_id, repo_full_name)
                );
                CREATE TABLE IF NOT EXISTS feedback_events (
                    id INTEGER PRIMARY KEY, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sandbox_fail_by_repo
                    ON feedback_events (json_extract(payload, '$.repo_full_name'))
                    WHERE json_extract(payload, '$.action') = 'sandbox_fail';
                CREATE TABLE IF NOT EXISTS shadow_logs (
                    request_id TEXT PRIMARY KEY, champion_version TEXT NOT NULL,
                    challenger_version TEXT NOT NULL, kendall_tau REAL NOT NULL,
                    top5_overlap REAL NOT NULL, champion_ms REAL NOT NULL,
                    challenger_ms REAL NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.execute(
                "INSERT OR IGNORE INTO bandit_state VALUES (1, ?)",
                (json.dumps(initial.to_state()),),
            )

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    @staticmethod
    def _policy(conn: sqlite3.Connection) -> LinUCBBandit:
        row = conn.execute("SELECT snapshot FROM bandit_state WHERE id = 1").fetchone()
        return LinUCBBandit.from_state(json.loads(row["snapshot"]))

    def policy(self) -> LinUCBBandit:
        with self.connection() as conn:
            return self._policy(conn)

    def serving_feedback(self) -> tuple[LinUCBBandit, dict[str, int]]:
        """Read the policy and per-repo failure counts from the same feedback snapshot."""
        with self.connection() as conn:
            conn.execute("BEGIN")
            policy = self._policy(conn)
            failures = conn.execute("""
                SELECT json_extract(payload, '$.repo_full_name') AS repo_full_name, COUNT(*)
                FROM feedback_events
                WHERE json_extract(payload, '$.action') = 'sandbox_fail'
                GROUP BY repo_full_name
            """)
            return policy, dict(failures)

    def record_served(self, request_id: str, items: list[CandidateItem], X: np.ndarray) -> None:
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT INTO served_candidates
                    (request_id, repo_full_name, feature_vector_json, recsys_score, bandit_bonus)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    (
                        request_id,
                        item.repo_full_name,
                        json.dumps(x.tolist()),
                        item.recsys_score,
                        item.bandit_bonus,
                    )
                    for item, x in zip(items, X, strict=True)
                ),
            )

    def apply_feedback(self, event: FeedbackEvent) -> tuple[int, float] | None:
        with self.connection() as conn:
            # Acquire the writer lock before reading the snapshot, including across workers.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT feature_vector_json FROM served_candidates
                WHERE request_id = ? AND repo_full_name = ?
            """,
                (event.request_id, event.repo_full_name),
            ).fetchone()
            if row is None:
                return None
            x = np.array(json.loads(row["feature_vector_json"]))
            policy = self._policy(conn)
            policy.update(x, event.reward)
            conn.execute(
                "UPDATE bandit_state SET snapshot = ? WHERE id = 1",
                (json.dumps(policy.to_state(), allow_nan=False),),
            )
            conn.execute(
                "INSERT INTO feedback_events (payload) VALUES (?)", (event.model_dump_json(),)
            )
            return policy.update_count, float(policy.score_batch(x[None, :])[0])

    def record_shadow(
        self,
        request_id: str,
        champion_version: str,
        challenger_version: str,
        kendall_tau: float,
        top5_overlap: float,
        champion_ms: float,
        challenger_ms: float,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO shadow_logs (request_id, champion_version, challenger_version,
                                         kendall_tau, top5_overlap, champion_ms, challenger_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    request_id,
                    champion_version,
                    challenger_version,
                    kendall_tau,
                    top5_overlap,
                    champion_ms,
                    challenger_ms,
                ),
            )

    def recent_shadow_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM shadow_logs ORDER BY rowid DESC LIMIT ?", (limit,)
                )
            ]

    def recent_feedback(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            return [
                json.loads(row["payload"])
                for row in conn.execute(
                    "SELECT payload FROM feedback_events ORDER BY id DESC LIMIT ?", (limit,)
                )
            ]

    def counts(self) -> dict[str, int]:
        with self.connection() as conn:
            return dict(
                conn.execute("""
                SELECT (SELECT count(*) FROM served_candidates) AS served_candidates,
                       (SELECT count(*) FROM feedback_events) AS feedback_events,
                       (SELECT count(*) FROM shadow_logs) AS shadow_logs
            """).fetchone()
            )
