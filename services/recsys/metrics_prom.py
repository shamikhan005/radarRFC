"""Prometheus collectors owned by one RecSys application."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class RecSysMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "recsys_recommend_requests_total",
            "Recommendation requests by HTTP status.",
            ["status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "recsys_recommend_latency_seconds",
            "Time to produce a recommendation response.",
            registry=self.registry,
        )
        self.feedback = Counter(
            "recsys_feedback_events_total",
            "Accepted feedback events.",
            ["action"],
            registry=self.registry,
        )
        self.updates = Counter(
            "recsys_bandit_updates_total",
            "Committed bandit updates.",
            registry=self.registry,
        )
        self.agreement = Gauge(
            "recsys_shadow_kendall_tau",
            "Latest champion/challenger Kendall tau.",
            registry=self.registry,
        )
        self.shadow_latency = Histogram(
            "recsys_shadow_latency_seconds",
            "Time spent scoring a shadow request.",
            registry=self.registry,
        )
