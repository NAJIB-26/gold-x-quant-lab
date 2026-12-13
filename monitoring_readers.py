"""Read existing artifacts and paper ledgers into monitoring component metrics."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from monitoring_freshness import assess_source
from monitoring_quality import check_time_series, verify_hash_chain
from monitoring_models import SourceFreshness
from paper_execution_metrics import summarize_run


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _latest(root: Path, pattern: str) -> Path | None:
    paths = sorted(root.glob(pattern), key=lambda item: item.stat().st_mtime, reverse=True)
    return paths[0] if paths else None


def read_price_source(root: Path, *, as_of_utc: str, max_age_seconds: float = 86400) -> tuple[dict[str, Any], list[str]]:
    path = root / "input_data" / "XAU_USD.csv"
    if not path.exists():
        path = _latest(root, "**/XAU_USD.csv") or path
    if not path.exists():
        source = assess_source(source_id="XAU_USD", observed_at_utc=as_of_utc, source_timestamp=None, max_age_seconds=max_age_seconds)
        return {**source.to_dict(), "input_hash": None}, ["XAU_USD.csv is missing"]
    errors: list[str] = []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        timestamp_key = next((key for key in ("datetime", "timestamp", "date") if rows and key in rows[0]), None)
        source_timestamp = rows[-1].get(timestamp_key) if timestamp_key and rows else None
        errors.extend(check_time_series(rows, as_of_utc))
        source = assess_source(source_id="XAU_USD", observed_at_utc=as_of_utc, source_timestamp=source_timestamp, max_age_seconds=max_age_seconds, row_count=len(rows), input_hash=_hash_file(path))
        return source.to_dict(), errors
    except (OSError, UnicodeError, csv.Error) as exc:
        source = assess_source(source_id="XAU_USD", observed_at_utc=as_of_utc, source_timestamp=None, max_age_seconds=max_age_seconds)
        return {**source.to_dict(), "freshness_status": "INVALID", "reason": f"unable to read CSV: {type(exc).__name__}"}, [f"XAU_USD.csv unreadable: {type(exc).__name__}"]


def read_latest_run(root: Path) -> tuple[dict[str, Any], list[str]]:
    path = _latest(root, "**/run_manifest.json")
    if not path:
        return {"status": "NOT_RUN", "metrics": {}}, ["no run_manifest.json found"]
    payload = _read_json(path)
    if payload is None:
        return {"status": "FAILED", "metrics": {"path": str(path)}}, [f"invalid run manifest: {path}"]
    overall = str(payload.get("overall_status", "UNKNOWN"))
    status = "HEALTHY" if overall in {"GO", "PASS", "COMPLETE"} else "BLOCKED"
    return {"status": status, "metrics": {"run_id": payload.get("run_id"), "overall_status": overall, "path": str(path)}}, []


def read_agent_trace(root: Path) -> tuple[dict[str, Any], list[str]]:
    path = _latest(root, "**/agent_trace.json")
    if not path:
        return {"status": "NOT_RUN", "metrics": {}}, ["no agent_trace.json found"]
    payload = _read_json(path)
    if payload is None:
        return {"status": "FAILED", "metrics": {}}, [f"invalid agent trace: {path}"]
    agents = payload.get("agents") or []
    counts: dict[str, int] = {}
    signal_count = 0
    for item in agents:
        status = str((item.get("signal_extraction") or {}).get("status", "not_recorded"))
        counts[status] = counts.get(status, 0) + 1
        signal_count += int(bool(item.get("experimental_signal")))
    return {"status": "HEALTHY", "metrics": {"agent_count": len(agents), "signal_count": signal_count, "signal_extraction_counts": counts, "path": str(path)}}, []


def read_paper_execution(root: Path) -> tuple[dict[str, Any], list[str]]:
    path = _latest(root, "**/paper_execution*.json") or _latest(root, "**/execution_result.json")
    if not path:
        return {"status": "NOT_RUN", "metrics": {}}, ["no paper execution output found"]
    payload = _read_json(path)
    if payload is None:
        return {"status": "FAILED", "metrics": {}}, [f"invalid paper execution output: {path}"]
    metrics = payload.get("metrics") or summarize_run(payload)
    status = "BLOCKED" if metrics.get("ledger_errors") else "HEALTHY"
    return {"status": status, "metrics": {**metrics, "path": str(path)}}, []


def read_risk_ledger(root: Path) -> tuple[dict[str, Any], list[str]]:
    path = _latest(root, "**/risk-events.jsonl") or _latest(root, "**/risk_events.jsonl")
    if not path:
        return {"status": "NOT_RUN", "metrics": {}}, ["no risk ledger found"]
    try:
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "FAILED", "metrics": {}}, [f"invalid risk ledger: {type(exc).__name__}"]
    errors = verify_hash_chain(events)
    counts: dict[str, int] = {}
    for event in events:
        event_type = str(event.get("event_type", "UNKNOWN"))
        counts[event_type] = counts.get(event_type, 0) + 1
    metrics = {"event_count": len(events), "event_type_counts": counts, "ledger_errors": errors, "path": str(path)}
    return {"status": "BLOCKED" if errors else "HEALTHY", "metrics": metrics}, (["risk ledger hash chain is invalid"] if errors else [])


def collect_artifact_components(root: str | Path, *, as_of_utc: str, price_max_age_seconds: float = 86400) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    root_path = Path(root)
    source, source_errors = read_price_source(root_path, as_of_utc=as_of_utc, max_age_seconds=price_max_age_seconds)
    readers = [read_latest_run, read_agent_trace, read_paper_execution, read_risk_ledger]
    components: dict[str, dict[str, Any]] = {}
    limitations = list(source_errors)
    for name, reader in zip(("pipeline", "signals", "paper_execution", "risk"), readers):
        component, errors = reader(root_path)
        components[name] = component
        limitations.extend(errors)
    quality_errors = []
    if source.get("freshness_status") == "FRESH" and source_errors:
        quality_errors.extend(source_errors)
    if quality_errors or source.get("freshness_status") in {"MISSING", "INVALID"}:
        components["data_quality"] = {"status": "BLOCKED", "metrics": {"errors": quality_errors or source_errors}}
    else:
        components["data_quality"] = {"status": "HEALTHY" if source.get("freshness_status") == "FRESH" else "DEGRADED", "metrics": {"errors": source_errors}}
    return [source], components, limitations
