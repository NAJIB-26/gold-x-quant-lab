"""Deterministic monitoring alert rules."""
from __future__ import annotations

from typing import Any

from monitoring_models import MonitoringAlert, MonitoringSnapshot
from monitoring_snapshot import canonical_hash


def _alert(snapshot: MonitoringSnapshot, category: str, severity: str, key: str, message: str, actual: Any, threshold: Any, evidence: list[dict[str, Any]]) -> MonitoringAlert:
    dedupe = f"{category}:{key}"
    return MonitoringAlert(
        alert_id="alert_" + canonical_hash({"run": snapshot.monitoring_run_id, "dedupe": dedupe})[:24],
        dedupe_key=dedupe,
        monitoring_run_id=snapshot.monitoring_run_id,
        category=category,
        severity=severity,
        status="OPEN",
        message=message,
        actual=actual,
        threshold=threshold,
        evidence=evidence,
        first_seen_utc=snapshot.as_of_utc,
        last_seen_utc=snapshot.as_of_utc,
    )


def evaluate_alerts(snapshot: MonitoringSnapshot) -> list[MonitoringAlert]:
    alerts: list[MonitoringAlert] = []
    for source in snapshot.sources:
        status = source.get("freshness_status")
        if status in {"MISSING", "INVALID"}:
            alerts.append(_alert(snapshot, "DATA", "CRITICAL", f"source:{source.get('source_id')}", f"Source {source.get('source_id')} is {status}", status, "FRESH", [{"source": source.get("source_id"), "reason": source.get("reason")}]))
        elif status == "STALE":
            alerts.append(_alert(snapshot, "DATA", "WARNING", f"source:{source.get('source_id')}", f"Source {source.get('source_id')} is stale", source.get("age_seconds"), source.get("max_age_seconds"), [{"source": source.get("source_id")}]))
    for name, component in snapshot.components.items():
        status = component.get("status")
        if status in {"BLOCKED", "FAILED"}:
            alerts.append(_alert(snapshot, "PIPELINE", "ERROR", f"component:{name}", f"Component {name} is {status}", status, "HEALTHY", [{"component": name, "reason": component.get("reason")}]))
    risk = snapshot.components.get("risk", {}).get("metrics", {})
    if snapshot.components.get("risk", {}).get("status") == "BLOCKED" or risk.get("risk_state") == "HALTED":
        alerts.append(_alert(snapshot, "RISK", "CRITICAL", "risk:halted", "Paper risk engine is halted", risk.get("risk_state"), "ACTIVE", [{"component": "risk"}]))
    drawdown = risk.get("drawdown_pct")
    limit = risk.get("max_drawdown_pct")
    if drawdown is not None and limit is not None and drawdown > limit:
        alerts.append(_alert(snapshot, "RISK", "CRITICAL", "risk:drawdown", "Paper drawdown exceeds configured limit", drawdown, limit, [{"component": "risk"}]))
    return alerts
