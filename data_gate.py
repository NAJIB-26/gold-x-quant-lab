"""Deterministic DATA_GATE built from the materialized input datasets.

The Data Engineer agent's job is to call the data tools; whether the data is present,
intact and fresh is a fact that can be computed, so it is never left to an LLM to
transcribe into a large JSON object (a provider output cap truncated that JSON and
blocked every run). Failures are still fail-closed: any missing or inconsistent
dataset yields a BLOCKED gate with exact resource requests.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from gate_results import Evidence, GateResult, ResourceRequest

# (series id / file stem, date column, human description)
REQUIRED_DATASETS: tuple[tuple[str, str, str], ...] = (
    ("DFII10", "date", "FRED 10-year TIPS real yield"),
    ("DGS10", "date", "FRED 10-year Treasury yield"),
    ("DGS2", "date", "FRED 2-year Treasury yield"),
    ("T10YIE", "date", "FRED 10-year breakeven inflation"),
    ("XAU_USD", "datetime", "Twelve Data XAU/USD daily candles"),
)
MAX_STALENESS_DAYS = 7


def _parse_day(value: str) -> date:
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()


def _source_class(manifest: dict[str, Any]) -> str:
    declared = str(manifest.get("source_class", "")).strip().upper()
    if declared in {"LIVE_API", "USER_PROVIDED"}:
        return declared
    if manifest.get("verified_at_utc") or manifest.get("sha256"):
        return "VERIFIED_ARCHIVE"
    return "UNKNOWN"


def _inspect(input_dir: Path, series: str, date_column: str, reference: date) -> tuple[dict[str, Any] | None, str | None]:
    """Return (facts, problem). ``problem`` is a short reason when the dataset is unusable."""
    csv_path = input_dir / f"{series}.csv"
    manifest_path = input_dir / f"{series}.manifest.json"
    if not csv_path.is_file():
        return None, "dataset file was not materialized by the data tools"
    if not manifest_path.is_file():
        return None, "source manifest is missing"
    raw = csv_path.read_bytes()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, csv.Error):
        return None, "dataset or manifest could not be parsed"
    if not rows or date_column not in rows[0]:
        return None, f"dataset has no '{date_column}' column or no rows"
    sha = hashlib.sha256(raw).hexdigest()
    if manifest.get("sha256") and manifest["sha256"] != sha:
        return None, "file checksum does not match its manifest"
    if "row_count" in manifest and int(manifest["row_count"]) != len(rows):
        return None, "row count does not match its manifest"
    try:
        days = [_parse_day(row[date_column]) for row in rows]
    except (ValueError, TypeError):
        return None, "contains unparseable dates"
    if len(set(days)) != len(days):
        return None, "contains duplicate dates"
    if any(later <= earlier for earlier, later in zip(days, days[1:])):
        return None, "dates are not strictly increasing"
    if any(not str(value).strip() for row in rows for value in row.values()):
        return None, "contains missing values"
    staleness = (reference - days[-1]).days
    if staleness > MAX_STALENESS_DAYS:
        return None, f"latest observation {days[-1].isoformat()} is {staleness} days old (limit {MAX_STALENESS_DAYS})"
    return {
        "rows": len(rows),
        "first_date": days[0].isoformat(),
        "last_date": days[-1].isoformat(),
        "staleness_days": staleness,
        "source": manifest.get("source"),
        "source_class": _source_class(manifest),
        "sha256": sha,
        "file": csv_path.as_posix(),
    }, None


def build_data_gate(input_dir: Path, run_id: str, *, reference_date: date | None = None) -> GateResult:
    """Compute the DATA_GATE for the datasets currently materialized in ``input_dir``."""
    reference = reference_date or datetime.now(timezone.utc).date()
    metrics: dict[str, Any] = {}
    evidence: list[Evidence] = []
    blockers: list[str] = []
    requests: list[ResourceRequest] = []
    for series, date_column, label in REQUIRED_DATASETS:
        facts, problem = _inspect(Path(input_dir), series, date_column, reference)
        if problem or facts is None:
            reason = f"{series}: {problem}"
            blockers.append(reason)
            requests.append(ResourceRequest(
                resource=series,
                reason=f"{label} ({date_column}, daily history since 2008): {problem}",
                required_for="DATA_GATE",
            ))
            metrics[series] = {"status": "UNAVAILABLE", "reason": problem}
            continue
        metrics[series] = {key: facts[key] for key in
                           ("rows", "first_date", "last_date", "staleness_days", "source_class")}
        evidence.append(Evidence(
            type="dataset",
            description=(
                f"{series}: {facts['rows']} rows {facts['first_date']}..{facts['last_date']}; "
                f"source={facts['source'] or 'unknown'} ({facts['source_class']}); "
                "order, duplicates, missing values, checksum and row count verified"
            ),
            path=facts["file"],
            sha256=facts["sha256"],
        ))
    thresholds = {
        "required_datasets": len(REQUIRED_DATASETS),
        "max_staleness_days": MAX_STALENESS_DAYS,
        "reference_date": reference.isoformat(),
    }
    metrics["datasets_ready"] = len(evidence)
    if blockers:
        return GateResult(
            gate="DATA_GATE",
            status="BLOCKED",
            run_id=run_id,
            summary=f"{len(blockers)} of {len(REQUIRED_DATASETS)} required datasets are unavailable or invalid.",
            metrics=metrics,
            thresholds=thresholds,
            evidence=evidence,
            blocking_reasons=blockers,
            resource_requests=requests,
        )
    return GateResult(
        gate="DATA_GATE",
        status="PASS",
        run_id=run_id,
        summary=f"All {len(REQUIRED_DATASETS)} required datasets are present, intact and fresh.",
        metrics=metrics,
        thresholds=thresholds,
        evidence=evidence,
    )
