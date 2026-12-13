"""Immutable contracts for monitoring snapshots, alerts, and daily reports."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


PAPER_FLAGS = {"paper_only": True, "live_execution_allowed": False}


@dataclass(frozen=True)
class SourceFreshness:
    source_id: str
    observed_at_utc: str
    source_timestamp: str | None
    age_seconds: float | None
    max_age_seconds: float
    freshness_status: str
    row_count: int | None = None
    input_hash: str | None = None
    fallback_used: bool = False
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComponentHealth:
    component: str
    status: str
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MonitoringSnapshot:
    monitoring_run_id: str
    as_of_utc: str
    report_date: str
    timezone: str
    rules_version: str
    input_manifest_hash: str
    sources: list[dict[str, Any]]
    components: dict[str, dict[str, Any]]
    open_alert_count: int = 0
    overall_status: str = "HEALTHY"
    paper_only: bool = True
    live_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MonitoringAlert:
    alert_id: str
    dedupe_key: str
    monitoring_run_id: str
    category: str
    severity: str
    status: str
    message: str
    actual: Any
    threshold: Any
    evidence: list[dict[str, Any]] = field(default_factory=list)
    first_seen_utc: str | None = None
    last_seen_utc: str | None = None
    paper_only: bool = True
    live_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DailyReport:
    report_id: str
    report_date: str
    report_version: int
    as_of_utc: str
    status: str
    snapshot_id: str
    sections: dict[str, Any]
    open_alerts: list[dict[str, Any]]
    audit: dict[str, Any]
    limitations: list[str] = field(default_factory=list)
    paper_only: bool = True
    live_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
