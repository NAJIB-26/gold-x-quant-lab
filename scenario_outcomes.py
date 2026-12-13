"""Deterministic resolution of registered scenarios using later price data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def _prices(data: pd.DataFrame) -> pd.Series:
    frame = data.copy()
    date_col = "date" if "date" in frame.columns else "datetime"
    dates = pd.to_datetime(frame[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    frame["date"] = dates
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date", keep="last")
    if frame.empty or (frame["close"] <= 0).any():
        raise ValueError("price data must contain positive close prices")
    return frame.set_index("date")["close"]


def _interval_score(lower: float, upper: float, actual: float, alpha: float) -> float:
    score = upper - lower
    if actual < lower:
        score += (2.0 / alpha) * (lower - actual)
    elif actual > upper:
        score += (2.0 / alpha) * (actual - upper)
    return float(score)


def resolve_record(record: dict[str, Any], price_data: pd.DataFrame, *, alpha: float = 0.20, path_definition: str = "close_only") -> dict[str, Any]:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if path_definition != "close_only":
        raise ValueError("v1 supports path_definition=close_only only")
    prices = _prices(price_data)
    anchor_date = pd.Timestamp(record["anchor_date"])
    future = prices.loc[prices.index > anchor_date].iloc[: int(record["horizon_bars"])]
    if len(future) < int(record["horizon_bars"]):
        return {
            "scenario_id": record["scenario_id"],
            "status": "INSUFFICIENT_DATA",
            "required_observations": int(record["horizon_bars"]),
            "available_observations": int(len(future)),
            "path_definition": path_definition,
            "metric_version": "measurement_v1",
        }

    anchor = float(record["anchor_price"])
    low, high = float(record["low"]), float(record["high"])
    endpoint_date, endpoint = future.index[-1], float(future.iloc[-1])
    low_return, high_return = low / anchor - 1.0, high / anchor - 1.0
    endpoint_return = endpoint / anchor - 1.0
    midpoint_return = ((low + high) / 2.0) / anchor - 1.0
    future_min, future_max = float(future.min()), float(future.max())
    outcome = {
        "scenario_id": record["scenario_id"],
        "run_id": record.get("run_id"),
        "horizon": record.get("horizon"),
        "scenario": record.get("scenario"),
        "anchor_date": record.get("anchor_date"),
        "trend_regime": record.get("trend_regime"),
        "volatility_regime": record.get("volatility_regime"),
        "status": "RESOLVED",
        "resolution_date": endpoint_date.date().isoformat(),
        "endpoint_price": endpoint,
        "endpoint_return_pct": endpoint_return * 100.0,
        "endpoint_hit": bool(low <= endpoint <= high),
        "path_hit": bool(future.between(low, high, inclusive="both").any()),
        "envelope_hit": bool(future_min >= low and future_max <= high),
        "realized_low": future_min,
        "realized_high": future_max,
        "range_width_pct": (high - low) / anchor * 100.0,
        "implied_midpoint_return_pct": midpoint_return * 100.0,
        "midpoint_error_pct": (endpoint_return - midpoint_return) * 100.0,
        "abs_midpoint_error_pct": abs(endpoint_return - midpoint_return) * 100.0,
        "interval_score_return": _interval_score(low_return, high_return, endpoint_return, alpha),
        "interval_score_price": _interval_score(low, high, endpoint, alpha),
        "alpha": alpha,
        "nominal_coverage": record.get("nominal_coverage"),
        "path_definition": path_definition,
        "metric_version": "measurement_v1",
        "evaluator_version": record.get("evaluator_version"),
    }
    return outcome


def resolve_records(records: Iterable[dict[str, Any]], price_data: pd.DataFrame, **kwargs: Any) -> list[dict[str, Any]]:
    return [resolve_record(record, price_data, **kwargs) for record in records]


def append_outcomes(path: str | Path, outcomes: Iterable[dict[str, Any]]) -> int:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if destination.exists():
        for line in destination.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if isinstance(item, dict) and item.get("scenario_id"):
                    existing.add(str(item["scenario_id"]))
            except json.JSONDecodeError:
                continue
    added = 0
    with destination.open("a", encoding="utf-8") as handle:
        for outcome in outcomes:
            if outcome.get("scenario_id") in existing:
                continue
            handle.write(json.dumps(outcome, ensure_ascii=False, sort_keys=True) + "\n")
            existing.add(str(outcome.get("scenario_id")))
            added += 1
    return added
