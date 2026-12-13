"""Build and persist one deterministic monitoring cycle from a JSON input file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from monitoring_alerts import evaluate_alerts
from monitoring_reporting import build_daily_report
from monitoring_snapshot import build_snapshot
from monitoring_store import MonitoringStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSON containing snapshot fields")
    parser.add_argument("--output", default="artifacts/monitoring")
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    payload = dict(payload)
    payload.pop("open_alert_count", None)
    snapshot = build_snapshot(**payload)
    alerts = evaluate_alerts(snapshot)
    snapshot = build_snapshot(**payload, open_alert_count=len(alerts))
    report = build_daily_report(snapshot, alerts)
    store = MonitoringStore(args.output)
    store.save_snapshot(snapshot)
    store.save_alerts(snapshot.monitoring_run_id, alerts)
    store.save_report(report)
    print(json.dumps({"status": report.status, "report_id": report.report_id, "alert_count": len(alerts)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
