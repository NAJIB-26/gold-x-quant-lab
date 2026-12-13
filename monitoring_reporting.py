"""Deterministic daily monitoring report builder."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from monitoring_models import DailyReport, MonitoringAlert, MonitoringSnapshot
from monitoring_snapshot import canonical_hash, snapshot_id


def build_daily_report(
    snapshot: MonitoringSnapshot,
    alerts: list[MonitoringAlert],
    *,
    report_version: int = 1,
    previous_report_id: str | None = None,
    limitations: list[str] | None = None,
) -> DailyReport:
    if report_version < 1:
        raise ValueError("report_version must be positive")
    open_alerts = [item.to_dict() for item in alerts if item.status == "OPEN"]
    status = "COMPLETE"
    if snapshot.overall_status == "BLOCKED":
        status = "BLOCKED"
    elif snapshot.overall_status == "DEGRADED" or limitations:
        status = "PARTIAL"
    sections = {
        "executive": {"overall_status": snapshot.overall_status, "open_alert_count": len(open_alerts)},
        "data_health": {"sources": snapshot.sources},
        "pipeline_health": {"components": snapshot.components},
        "paper_execution": snapshot.components.get("paper_execution", {}),
        "risk_and_capital": snapshot.components.get("risk", {}),
        "signal_health": snapshot.components.get("signals", {}),
    }
    audit = {
        "input_manifest_hash": snapshot.input_manifest_hash,
        "rules_version": snapshot.rules_version,
        "report_hash": "pending",
        "previous_report_id": previous_report_id,
    }
    report = DailyReport(
        report_id=f"report_{snapshot.report_date}_{report_version}",
        report_date=snapshot.report_date,
        report_version=report_version,
        as_of_utc=snapshot.as_of_utc,
        status=status,
        snapshot_id=snapshot_id(snapshot),
        sections=sections,
        open_alerts=open_alerts,
        audit=audit,
        limitations=list(limitations or []),
    )
    unsigned = report.to_dict()
    unsigned["audit"] = {**audit, "report_hash": ""}
    report_hash = canonical_hash(unsigned)
    return replace(report, audit={**audit, "report_hash": report_hash})


def render_markdown(report: DailyReport) -> str:
    executive = report.sections.get("executive", {})
    lines = [
        f"# Gold X Quant Lab — Daily Monitoring Report ({report.report_date})",
        "",
        f"- Status: `{report.status}`",
        f"- As of UTC: `{report.as_of_utc}`",
        f"- Snapshot: `{report.snapshot_id}`",
        f"- Open alerts: `{executive.get('open_alert_count', 0)}`",
        "- Paper only: `true`",
        "- Live execution allowed: `false`",
        "",
        "## Executive status",
        "",
        f"Overall component status: `{executive.get('overall_status', 'UNKNOWN')}`",
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in (report.limitations or ["None recorded."]))
    lines += ["", "## Audit", "", f"- Input manifest hash: `{report.audit['input_manifest_hash']}`", f"- Rules version: `{report.audit['rules_version']}`", f"- Report hash: `{report.audit['report_hash']}`", ""]
    return "\n".join(lines)


def report_json(report: DailyReport) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
