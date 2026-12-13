"""Validated paper-only research signals emitted by agents."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

ACTIONS = {"BUY", "SELL", "HOLD", "REDUCE", "NO_ACTION"}
STATUSES = {"PROPOSED", "UNDER_REVIEW", "ACCEPTED_FOR_PAPER", "REJECTED", "BLOCKED", "EXECUTED_PAPER", "RESOLVED"}


def _signal_id(payload: dict[str, Any]) -> str:
    identity = {key: payload.get(key) for key in ("run_id", "agent", "created_at_utc", "action", "horizon", "anchor_date", "anchor_price")}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sig_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class ResearchSignal:
    signal_id: str
    run_id: str
    agent: str
    created_at_utc: str
    action: str
    horizon: str
    anchor_date: str
    anchor_price: float
    range_low: float
    range_high: float
    agent_confidence: float
    rationale_summary: str
    evidence: list[dict[str, Any]]
    failure_condition: str
    data_gaps: list[dict[str, Any]]
    status: str = "PROPOSED"
    entry_price: float | None = None
    take_profit: float | None = None
    stop_loss: float | None = None
    market_regime: dict[str, Any] | None = None
    policy_version: str = "agent_signal_v1"
    signal_type: str = "experimental_decision"
    confidence_type: str = "subjective_uncalibrated"
    paper_only: bool = True
    live_execution_allowed: bool = False

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.action not in ACTIONS:
            errors.append(f"unsupported action: {self.action}")
        if self.status not in STATUSES:
            errors.append(f"unsupported status: {self.status}")
        if self.range_low <= 0 or self.range_high <= 0 or self.range_low > self.range_high:
            errors.append("expected range must contain positive low <= high")
        if self.anchor_price <= 0:
            errors.append("anchor_price must be positive")
        if not 0 <= self.agent_confidence <= 1:
            errors.append("agent_confidence must be between 0 and 1")
        if not self.rationale_summary.strip():
            errors.append("rationale_summary is required")
        if not self.failure_condition.strip():
            errors.append("failure_condition is required")
        if self.confidence_type != "subjective_uncalibrated":
            errors.append("agent confidence must be explicitly uncalibrated")
        if self.signal_type != "experimental_decision":
            errors.append("signal_type must be experimental_decision")
        if self.paper_only is not True:
            errors.append("paper_only must be true")
        if self.live_execution_allowed is not False:
            errors.append("live_execution_allowed must be false")
        return errors

    def to_dict(self) -> dict[str, Any]:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid research signal: " + "; ".join(errors))
        payload = asdict(self)
        payload["expected_range"] = {"low": self.range_low, "high": self.range_high, "midpoint": (self.range_low + self.range_high) / 2.0}
        del payload["range_low"], payload["range_high"]
        return payload


def signal_from_payload(payload: dict[str, Any], *, run_id: str, agent: str, created_at_utc: str) -> ResearchSignal | None:
    """Extract the optional nested experimental signal from gate metrics."""
    raw = payload.get("metrics", {}).get("experimental_signal") if isinstance(payload.get("metrics"), dict) else None
    if not isinstance(raw, dict):
        return None
    expected = raw.get("expected_range", {})
    if not isinstance(expected, dict):
        return None
    base = {
        "run_id": run_id,
        "agent": agent,
        "created_at_utc": created_at_utc,
        "action": raw.get("action", "NO_ACTION"),
        "horizon": raw.get("horizon", "unspecified"),
        "anchor_date": raw.get("anchor_date", "unspecified"),
        "anchor_price": raw.get("anchor_price", 0),
    }
    return ResearchSignal(
        signal_id=_signal_id(base),
        **base,
        range_low=expected.get("low", 0),
        range_high=expected.get("high", 0),
        agent_confidence=raw.get("agent_confidence", 0),
        rationale_summary=raw.get("rationale_summary", ""),
        evidence=raw.get("evidence", []),
        failure_condition=raw.get("failure_condition", ""),
        data_gaps=raw.get("data_gaps", []),
        status=raw.get("status", "PROPOSED"),
        entry_price=raw.get("entry_price"),
        take_profit=raw.get("take_profit"),
        stop_loss=raw.get("stop_loss"),
        market_regime=raw.get("market_regime"),
    )
