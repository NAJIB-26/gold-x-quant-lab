"""Build point-in-time monitoring snapshots without mutating source ledgers."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from monitoring_freshness import overall_source_status
from monitoring_models import MonitoringSnapshot


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _status(components: dict[str, dict[str, Any]], source_status: str) -> str:
    states = {item.get("status") for item in components.values()}
    if source_status == "BLOCKED" or "BLOCKED" in states or "FAILED" in states:
        return "BLOCKED" if source_status == "BLOCKED" or "BLOCKED" in states else "FAILED"
    if source_status == "DEGRADED" or "DEGRADED" in states:
        return "DEGRADED"
    return "HEALTHY"


def build_snapshot(
    *,
    monitoring_run_id: str,
    as_of_utc: str,
    report_date: str,
    sources: list[dict[str, Any]],
    components: dict[str, dict[str, Any]],
    rules_version: str = "monitoring_v1",
    timezone_name: str = "UTC",
    open_alert_count: int = 0,
) -> MonitoringSnapshot:
    if datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).tzinfo is None:
        raise ValueError("as_of_utc must include a timezone")
    if not monitoring_run_id or not report_date or not rules_version:
        raise ValueError("monitoring_run_id, report_date, and rules_version are required")
    manifest = {
        "monitoring_run_id": monitoring_run_id,
        "as_of_utc": as_of_utc,
        "report_date": report_date,
        "sources": sources,
        "components": components,
        "rules_version": rules_version,
    }
    return MonitoringSnapshot(
        monitoring_run_id=monitoring_run_id,
        as_of_utc=as_of_utc,
        report_date=report_date,
        timezone=timezone_name,
        rules_version=rules_version,
        input_manifest_hash=canonical_hash(manifest),
        sources=sources,
        components=components,
        open_alert_count=max(0, int(open_alert_count)),
        overall_status=_status(components, overall_source_status(sources)),
    )


def snapshot_id(snapshot: MonitoringSnapshot) -> str:
    return "snapshot_" + canonical_hash(snapshot.to_dict())[:24]
