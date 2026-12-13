"""Point-in-time freshness checks for monitoring sources."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from monitoring_models import SourceFreshness


def parse_utc(value: str) -> datetime:
    text = value.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def assess_source(
    *,
    source_id: str,
    observed_at_utc: str,
    source_timestamp: str | None,
    max_age_seconds: float,
    row_count: int | None = None,
    input_hash: str | None = None,
    fallback_used: bool = False,
) -> SourceFreshness:
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be non-negative")
    observed = parse_utc(observed_at_utc)
    if not source_timestamp:
        return SourceFreshness(source_id, observed.isoformat(), None, None, max_age_seconds, "MISSING", row_count, input_hash, fallback_used, "source timestamp is missing")
    try:
        source_time = parse_utc(source_timestamp)
    except (TypeError, ValueError) as exc:
        return SourceFreshness(source_id, observed.isoformat(), str(source_timestamp), None, max_age_seconds, "INVALID", row_count, input_hash, fallback_used, f"invalid timestamp: {type(exc).__name__}")
    age = (observed - source_time).total_seconds()
    if age < 0:
        return SourceFreshness(source_id, observed.isoformat(), source_time.isoformat(), age, max_age_seconds, "INVALID", row_count, input_hash, fallback_used, "source timestamp is in the future")
    status = "FRESH" if age <= max_age_seconds else "STALE"
    return SourceFreshness(source_id, observed.isoformat(), source_time.isoformat(), age, max_age_seconds, status, row_count, input_hash, fallback_used, None)


def overall_source_status(sources: list[dict[str, Any]]) -> str:
    statuses = {item.get("freshness_status") for item in sources}
    if statuses & {"MISSING", "INVALID"}:
        return "BLOCKED"
    if "STALE" in statuses:
        return "DEGRADED"
    return "HEALTHY"
