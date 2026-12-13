"""Deterministic aggregate metrics and uncertainty intervals."""
from __future__ import annotations

import math
from typing import Any, Iterable


def sample_reliability(n: int) -> str:
    if n < 10:
        return "BLOCKED"
    if n < 30:
        return "PRELIMINARY"
    if n < 100:
        return "USABLE"
    return "STRONGER_EVIDENCE"


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n < 1 or successes < 0 or successes > n:
        return None, None
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def binary_metric(values: Iterable[bool | None]) -> dict[str, Any]:
    clean = [bool(value) for value in values if value is not None]
    n = len(clean)
    successes = sum(clean)
    lower, upper = wilson_interval(successes, n)
    return {
        "successes": successes,
        "n": n,
        "rate": successes / n if n else None,
        "rate_pct": successes / n * 100.0 if n else None,
        "wilson_lower": lower,
        "wilson_upper": upper,
        "wilson_lower_pct": lower * 100.0 if lower is not None else None,
        "wilson_upper_pct": upper * 100.0 if upper is not None else None,
        "sample_reliability": sample_reliability(n),
        "metric_version": "measurement_v1",
    }


def aggregate_outcomes(outcomes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    resolved = [item for item in outcomes if item.get("status") == "RESOLVED"]
    result: dict[str, Any] = {
        "metric_version": "measurement_v1",
        "resolved_observations": len(resolved),
        "endpoint_hit": binary_metric(item.get("endpoint_hit") for item in resolved),
        "path_hit": binary_metric(item.get("path_hit") for item in resolved),
        "envelope_hit": binary_metric(item.get("envelope_hit") for item in resolved),
    }
    for field in ("range_width_pct", "abs_midpoint_error_pct", "interval_score_return", "interval_score_price"):
        values = [float(item[field]) for item in resolved if item.get(field) is not None]
        result[field] = {
            "n": len(values),
            "mean": sum(values) / len(values) if values else None,
            "median": sorted(values)[len(values) // 2] if values else None,
            "sample_reliability": sample_reliability(len(values)),
            "metric_version": "measurement_v1",
        }
    return result


def grouped_metrics(
    outcomes: Iterable[dict[str, Any]],
    dimensions: tuple[str, ...] = ("horizon", "scenario", "trend_regime", "volatility_regime"),
) -> list[dict[str, Any]]:
    """Aggregate resolved outcomes by explicit, auditable dimensions."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in outcomes:
        if item.get("status") != "RESOLVED":
            continue
        key = tuple(item.get(dimension) for dimension in dimensions)
        groups.setdefault(key, []).append(item)
    rows: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda value: tuple("" if item is None else str(item) for item in value)):
        row = {dimension: value for dimension, value in zip(dimensions, key)}
        row.update(aggregate_outcomes(groups[key]))
        rows.append(row)
    return rows
