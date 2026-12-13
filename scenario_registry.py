"""Deterministic, append-only registry for research scenarios."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "scenario_registry_v1"
METRIC_VERSION = "measurement_v1"


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def scenario_id(payload: dict[str, Any]) -> str:
    identity = {
        key: payload.get(key)
        for key in ("run_id", "as_of", "anchor_date", "anchor_price", "horizon", "scenario", "low", "high")
    }
    return "scn_" + hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ScenarioRecord:
    scenario_id: str
    run_id: str
    created_at_utc: str
    as_of: str | None
    anchor_date: str
    anchor_price: float
    horizon: str
    horizon_bars: int
    scenario: str
    low: float
    high: float
    rationale: str
    evidence: list[dict[str, Any]]
    trend_regime: str | None
    volatility_regime: str | None
    momentum_20d_pct: float | None
    volatility_20d_ann_pct: float | None
    price_sha256: str | None = None
    evaluator_version: str = "scenario_evaluator_v2"
    schema_version: str = SCHEMA_VERSION
    metric_version: str = METRIC_VERSION
    status: str = "OPEN"
    nominal_coverage: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_record(
    scenario: dict[str, Any],
    *,
    run_id: str,
    anchor_date: str,
    anchor_price: float,
    horizon_bars: int,
    market_state: dict[str, Any] | None = None,
    price_sha256: str | None = None,
    created_at_utc: str | None = None,
) -> ScenarioRecord:
    payload = {
        "run_id": run_id,
        "as_of": scenario.get("as_of"),
        "anchor_date": anchor_date,
        "anchor_price": float(anchor_price),
        "horizon": scenario["horizon"],
        "scenario": scenario["scenario"],
        "low": float(scenario["low"]),
        "high": float(scenario["high"]),
    }
    record_id = scenario_id(payload)
    state = market_state or {}
    return ScenarioRecord(
        scenario_id=record_id,
        run_id=run_id,
        created_at_utc=created_at_utc or datetime.now(timezone.utc).isoformat(),
        as_of=scenario.get("as_of"),
        anchor_date=anchor_date,
        anchor_price=float(anchor_price),
        horizon=scenario["horizon"],
        horizon_bars=int(horizon_bars),
        scenario=scenario["scenario"],
        low=float(scenario["low"]),
        high=float(scenario["high"]),
        rationale=str(scenario.get("rationale", "")),
        evidence=list(scenario.get("evidence", [])),
        trend_regime=state.get("trend_regime"),
        volatility_regime=state.get("volatility_regime"),
        momentum_20d_pct=state.get("momentum", None) * 100 if state.get("momentum") is not None else None,
        volatility_20d_ann_pct=state.get("volatility_ann", None) * 100 if state.get("volatility_ann") is not None else None,
        price_sha256=price_sha256,
        nominal_coverage=scenario.get("nominal_coverage"),
    )


class ScenarioRegistry:
    """Append-only JSONL registry; existing records are never overwritten."""

    def __init__(self, path: str | Path = "artifacts/scenarios/registry.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ScenarioRecord) -> bool:
        existing = {item.get("scenario_id") for item in self.iter_records()}
        if record.scenario_id in existing:
            return False
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        return True

    def append_many(self, records: Iterable[ScenarioRecord]) -> int:
        return sum(1 for record in records if self.append(record))

    def iter_records(self) -> Iterable[dict[str, Any]]:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and item.get("scenario_id"):
                yield item
