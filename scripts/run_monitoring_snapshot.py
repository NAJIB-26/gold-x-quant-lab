"""Build and persist one deterministic monitoring cycle from a JSON input file."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from monitoring_alerts import evaluate_alerts
from monitoring_reporting import build_daily_report
from monitoring_readers import collect_artifact_components
from monitoring_snapshot import build_snapshot
from monitoring_store import MonitoringStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="JSON containing snapshot fields")
    parser.add_argument("--artifacts-root", help="Read the latest real artifacts and ledgers")
    parser.add_argument("--as-of-utc", help="Observation cutoff; defaults to current UTC")
    parser.add_argument("--report-date", help="Report date; defaults to as-of UTC date")
    parser.add_argument("--run-id", help="Monitoring run id; defaults to a UTC timestamp")
    parser.add_argument("--output", default="artifacts/monitoring")
    args = parser.parse_args()
    as_of = args.as_of_utc or datetime.now(timezone.utc).isoformat()
    report_date = args.report_date or as_of[:10]
    run_id = args.run_id or "monitoring_" + datetime.fromisoformat(as_of.replace("Z", "+00:00")).strftime("%Y%m%dT%H%M%SZ")
    if args.artifacts_root:
        sources, components, limitations = collect_artifact_components(args.artifacts_root, as_of_utc=as_of)
        payload = {"monitoring_run_id": run_id, "as_of_utc": as_of, "report_date": report_date, "sources": sources, "components": components}
    elif args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        limitations = []
    else:
        parser.error("one of --input or --artifacts-root is required")
    payload = dict(payload)
    payload.pop("open_alert_count", None)
    snapshot = build_snapshot(**payload)
    alerts = evaluate_alerts(snapshot)
    snapshot = build_snapshot(**payload, open_alert_count=len(alerts))
    report = build_daily_report(snapshot, alerts, limitations=limitations)
    store = MonitoringStore(args.output)
    store.save_snapshot(snapshot)
    store.save_alerts(snapshot.monitoring_run_id, alerts)
    store.save_report(report)
    print(json.dumps({"status": report.status, "report_id": report.report_id, "alert_count": len(alerts)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
