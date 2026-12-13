"""Deterministic paper-trading decisions derived from registered scenarios.

This module produces research decisions only. It never submits live orders.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Decision:
    scenario_id: str
    decision_date: str
    action: str
    direction: int
    reference_price: float
    entry_threshold: float | None
    take_profit: float | None
    stop_loss: float | None
    decision_source: str = "deterministic_range_policy"
    policy_version: str = "range_policy_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RangeDecisionPolicy:
    """A transparent range policy for experimental paper evaluation.

    Bullish scenarios open long positions; bearish scenarios open short
    positions. Base scenarios remain HOLD. The midpoint must imply at least
    ``min_expected_return`` in the proposed direction. Entry is evaluated at
    the anchor close, but execution is deferred to the next observation.
    """

    def __init__(self, min_expected_return: float = 0.0) -> None:
        if min_expected_return < 0:
            raise ValueError("min_expected_return must be non-negative")
        self.min_expected_return = float(min_expected_return)

    def decide(self, record: dict[str, Any]) -> Decision:
        anchor = float(record["anchor_price"])
        low, high = float(record["low"]), float(record["high"])
        midpoint = (low + high) / 2.0
        scenario = str(record.get("scenario", "base"))
        expected = midpoint / anchor - 1.0
        action, direction = "HOLD", 0
        entry_threshold = None
        take_profit = stop_loss = None
        if scenario == "bullish" and expected >= self.min_expected_return:
            action, direction = "BUY", 1
            entry_threshold, take_profit, stop_loss = anchor, high, low
        elif scenario == "bearish" and -expected >= self.min_expected_return:
            action, direction = "SELL", -1
            entry_threshold, take_profit, stop_loss = anchor, low, high
        return Decision(
            scenario_id=str(record["scenario_id"]),
            decision_date=str(record["anchor_date"]),
            action=action,
            direction=direction,
            reference_price=anchor,
            entry_threshold=entry_threshold,
            take_profit=take_profit,
            stop_loss=stop_loss,
            decision_source="deterministic_range_policy",
        )


def decision_from_research_signal(signal: dict[str, Any], horizon_bars: int) -> tuple[Decision, dict[str, Any]]:
    """Convert a validated paper-only agent signal to the execution contract."""
    if signal.get("paper_only") is not True or signal.get("live_execution_allowed") is not False:
        raise ValueError("research signal is not paper-only")
    if signal.get("signal_type") != "experimental_decision":
        raise ValueError("unsupported research signal type")
    expected = signal.get("expected_range", {})
    if not isinstance(expected, dict) or expected.get("low") is None or expected.get("high") is None:
        raise ValueError("research signal expected_range is incomplete")
    action = str(signal.get("action", "NO_ACTION"))
    direction = 1 if action == "BUY" else -1 if action == "SELL" else 0
    low, high = float(expected["low"]), float(expected["high"])
    anchor = float(signal["anchor_price"])
    decision = Decision(
        scenario_id=str(signal["signal_id"]),
        decision_date=str(signal["anchor_date"]),
        action=action,
        direction=direction,
        reference_price=anchor,
        entry_threshold=(signal.get("entry_price") or anchor) if direction else None,
        take_profit=signal.get("take_profit") or (high if direction == 1 else low if direction == -1 else None),
        stop_loss=signal.get("stop_loss") or (low if direction == 1 else high if direction == -1 else None),
        decision_source="agent_research_signal",
        policy_version=str(signal.get("policy_version", "agent_signal_v1")),
    )
    record = {
        "scenario_id": decision.scenario_id,
        "anchor_date": signal["anchor_date"],
        "anchor_price": anchor,
        "horizon_bars": int(horizon_bars),
        "low": low,
        "high": high,
        "scenario": "bullish" if direction == 1 else "bearish" if direction == -1 else "base",
    }
    return decision, record
