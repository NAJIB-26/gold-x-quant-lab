"""Deterministic data and ledger quality checks."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def check_time_series(rows: Iterable[dict[str, Any]], as_of_utc: str) -> list[str]:
    errors: list[str] = []
    previous: datetime | None = None
    seen: set[str] = set()
    cutoff = _parse(as_of_utc)
    for index, row in enumerate(rows):
        timestamp = row.get("timestamp") or row.get("source_timestamp") or row.get("date")
        if not timestamp:
            errors.append(f"row {index}: missing timestamp")
            continue
        key = str(timestamp)
        if key in seen:
            errors.append(f"row {index}: duplicate timestamp {key}")
        seen.add(key)
        try:
            current = _parse(key)
        except (TypeError, ValueError):
            errors.append(f"row {index}: invalid timestamp {key}")
            continue
        if current > cutoff:
            errors.append(f"row {index}: future timestamp {key}")
        if previous is not None and current <= previous:
            errors.append(f"row {index}: timestamps are not strictly increasing")
        previous = current
        if "close" in row:
            try:
                if float(row["close"]) <= 0:
                    errors.append(f"row {index}: close must be positive")
            except (TypeError, ValueError):
                errors.append(f"row {index}: close is not numeric")
    return errors


def check_missingness(rows: Iterable[dict[str, Any]], fields: Iterable[str], max_missing_fraction: float = 0.0) -> list[str]:
    materialized = list(rows)
    if not 0 <= max_missing_fraction <= 1:
        raise ValueError("max_missing_fraction must be between 0 and 1")
    errors: list[str] = []
    if not materialized:
        return ["no rows available"]
    for field in fields:
        missing = sum(1 for row in materialized if row.get(field) in (None, ""))
        fraction = missing / len(materialized)
        if fraction > max_missing_fraction:
            errors.append(f"field {field} missing_fraction={fraction:.6f} exceeds {max_missing_fraction:.6f}")
    return errors


def verify_hash_chain(events: Iterable[dict[str, Any]]) -> list[str]:
    import hashlib
    import json

    errors: list[str] = []
    previous = None
    for item in events:
        if item.get("previous_event_hash") != previous:
            errors.append(f"broken previous hash at {item.get('event_id')}")
        body = {key: item[key] for key in item if key != "event_hash"}
        expected = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        if item.get("event_hash") != expected:
            errors.append(f"invalid event hash at {item.get('event_id')}")
        previous = item.get("event_hash")
    return errors
