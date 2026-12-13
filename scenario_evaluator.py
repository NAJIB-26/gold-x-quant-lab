"""Deterministic evaluation of range-based XAU/USD scenarios.

The evaluator compares a scenario's implied forward-return range with every
historical forward return available at the same horizon. It also verifies the
realized outcome when the scenario's as-of date is old enough. It does not use
an LLM, does not optimize scenario bounds, and does not turn a scenario into a
trading signal.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from scenarios import PriceScenario


HORIZON_BARS = {
    "daily": 1,
    "monthly": 21,
    "3m": 63,
    "6m": 126,
    "12m": 252,
}
DEFAULT_MIN_OBSERVATIONS = 30


@dataclass(frozen=True)
class ScenarioEvaluation:
    horizon: str
    scenario: str
    as_of: str | None
    anchor_date: str | None
    anchor_price: float | None
    low: float
    high: float
    historical_observations: int
    historical_coverage_pct: float | None
    historical_return_p05_pct: float | None
    historical_return_p50_pct: float | None
    historical_return_p95_pct: float | None
    implied_low_return_pct: float | None
    implied_high_return_pct: float | None
    realized_date: str | None
    realized_price: float | None
    realized_return_pct: float | None
    realized_in_range: bool | None
    status: str
    blocking_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_prices(prices: pd.DataFrame) -> pd.Series:
    frame = prices.copy()
    if "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_localize(None)
    elif "datetime" in frame.columns:
        dates = pd.to_datetime(frame["datetime"], errors="coerce", utc=True).dt.tz_localize(None)
    else:
        raise ValueError("price data must contain date or datetime")
    if "close" not in frame.columns:
        raise ValueError("price data must contain close")
    frame["date"] = dates
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date")
    frame = frame.drop_duplicates("date", keep="last")
    if frame.empty or (frame["close"] <= 0).any():
        raise ValueError("price data must contain positive close prices")
    return frame.set_index("date")["close"]


def _scenario_from_mapping(item: dict[str, Any]) -> PriceScenario:
    # Scenario files may omit validated because the evaluator owns this rule.
    normalized = dict(item)
    normalized.pop("as_of", None)
    normalized.setdefault("validated", False)
    return PriceScenario(**normalized)


def _anchor(prices: pd.Series, as_of: str | None) -> tuple[pd.Timestamp, float] | None:
    if as_of:
        requested = pd.Timestamp(as_of)
        if requested.tzinfo is not None:
            requested = requested.tz_localize(None)
        eligible = prices.loc[prices.index <= requested]
    else:
        eligible = prices
    if eligible.empty:
        return None
    return eligible.index[-1], float(eligible.iloc[-1])


def _historical_forward_returns(
    prices: pd.Series, bars: int, latest_anchor: pd.Timestamp | None = None
) -> pd.Series:
    returns = prices.shift(-bars).div(prices).sub(1.0).dropna()
    if latest_anchor is not None:
        returns = returns.loc[returns.index <= latest_anchor]
    return returns


def evaluate_scenarios(
    prices: pd.DataFrame | pd.Series,
    scenarios: Iterable[dict[str, Any] | PriceScenario],
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> dict[str, Any]:
    """Evaluate scenarios against historical forward-return distributions."""
    if min_observations < 1:
        raise ValueError("min_observations must be positive")
    series = _load_prices(prices) if isinstance(prices, pd.DataFrame) else prices.sort_index()
    if series.empty:
        raise ValueError("price data is empty")

    results: list[ScenarioEvaluation] = []
    for raw in scenarios:
        scenario = raw if isinstance(raw, PriceScenario) else _scenario_from_mapping(raw)
        validation_errors = scenario.validate()
        if validation_errors:
            results.append(ScenarioEvaluation(
                horizon=scenario.horizon, scenario=scenario.scenario, as_of=None,
                anchor_date=None, anchor_price=None, low=scenario.low, high=scenario.high,
                historical_observations=0, historical_coverage_pct=None,
                historical_return_p05_pct=None, historical_return_p50_pct=None,
                historical_return_p95_pct=None, implied_low_return_pct=None,
                implied_high_return_pct=None, realized_date=None, realized_price=None,
                realized_return_pct=None, realized_in_range=None, status="BLOCKED",
                blocking_reason="; ".join(validation_errors),
            ))
            continue

        # as_of is deliberately optional in PriceScenario so the same schema can
        # describe a current scenario. Read it only as metadata, never as a signal.
        raw_as_of = raw.get("as_of") if isinstance(raw, dict) else None
        anchor = _anchor(series, raw_as_of)
        bars = HORIZON_BARS[scenario.horizon]
        if anchor is None:
            results.append(_blocked(scenario, "no price observation exists on or before as_of"))
            continue
        anchor_date, anchor_price = anchor
        # For a historical as-of evaluation, only information available by that
        # date may define the calibration distribution.
        forwards = _historical_forward_returns(
            series, bars, latest_anchor=anchor_date if raw_as_of else None
        )
        implied_low = scenario.low / anchor_price - 1.0
        implied_high = scenario.high / anchor_price - 1.0
        in_range = forwards.between(implied_low, implied_high, inclusive="both")
        observations = int(len(forwards))
        enough = observations >= min_observations

        realized_date = realized_price = realized_return = None
        realized_in_range = None
        if raw_as_of:
            future_dates = series.index[series.index > anchor_date]
            target_date = future_dates[bars - 1] if len(future_dates) >= bars else None
            if target_date is not None:
                realized_date = target_date.date().isoformat()
                realized_price = float(series.loc[target_date])
                realized_return = realized_price / anchor_price - 1.0
                realized_in_range = bool(implied_low <= realized_return <= implied_high)

        results.append(ScenarioEvaluation(
            horizon=scenario.horizon, scenario=scenario.scenario,
            as_of=raw_as_of, anchor_date=anchor_date.date().isoformat(),
            anchor_price=round(anchor_price, 8), low=scenario.low, high=scenario.high,
            historical_observations=observations,
            historical_coverage_pct=round(float(in_range.mean() * 100.0), 4) if observations else None,
            historical_return_p05_pct=round(float(forwards.quantile(0.05) * 100.0), 4) if observations else None,
            historical_return_p50_pct=round(float(forwards.quantile(0.50) * 100.0), 4) if observations else None,
            historical_return_p95_pct=round(float(forwards.quantile(0.95) * 100.0), 4) if observations else None,
            implied_low_return_pct=round(implied_low * 100.0, 4),
            implied_high_return_pct=round(implied_high * 100.0, 4),
            realized_date=realized_date, realized_price=round(realized_price, 8) if realized_price is not None else None,
            realized_return_pct=round(realized_return * 100.0, 4) if realized_return is not None else None,
            realized_in_range=realized_in_range,
            status="EVALUATED" if enough else "BLOCKED",
            blocking_reason=None if enough else f"only {observations} historical observations; need {min_observations}",
        ))

    return {
        "evaluator": "scenario_evaluator_v1",
        "horizon_bars": HORIZON_BARS,
        "min_observations": min_observations,
        "price_start": series.index[0].date().isoformat(),
        "price_end": series.index[-1].date().isoformat(),
        "scenario_count": len(results),
        "evaluations": [item.to_dict() for item in results],
    }


def _blocked(scenario: PriceScenario, reason: str) -> ScenarioEvaluation:
    return ScenarioEvaluation(
        horizon=scenario.horizon, scenario=scenario.scenario, as_of=None,
        anchor_date=None, anchor_price=None, low=scenario.low, high=scenario.high,
        historical_observations=0, historical_coverage_pct=None,
        historical_return_p05_pct=None, historical_return_p50_pct=None,
        historical_return_p95_pct=None, implied_low_return_pct=None,
        implied_high_return_pct=None, realized_date=None, realized_price=None,
        realized_return_pct=None, realized_in_range=None, status="BLOCKED",
        blocking_reason=reason,
    )


def evaluate_scenario_file(
    price_csv: str | Path,
    scenario_json: str | Path,
    output_json: str | Path,
    output_csv: str | Path | None = None,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
) -> dict[str, Any]:
    prices = pd.read_csv(price_csv)
    raw = json.loads(Path(scenario_json).read_text(encoding="utf-8"))
    scenarios = raw.get("scenarios", raw) if isinstance(raw, dict) else raw
    if not isinstance(scenarios, list):
        raise ValueError("scenario JSON must be a list or an object with a scenarios list")
    report = evaluate_scenarios(prices, scenarios, min_observations=min_observations)
    report["price_sha256"] = sha256_file(price_csv)
    report["scenario_sha256"] = sha256_file(scenario_json)
    destination = Path(output_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output_csv:
        rows = report["evaluations"]
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["status"])
            writer.writeheader()
            writer.writerows(rows)
    return report
