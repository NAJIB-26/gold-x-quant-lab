"""Validated paper-only research signals and safe extraction diagnostics."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

ACTIONS = {"BUY", "SELL", "HOLD", "REDUCE", "NO_ACTION"}
STATUSES = {"PROPOSED", "UNDER_REVIEW", "ACCEPTED_FOR_PAPER", "REJECTED", "BLOCKED", "EXECUTED_PAPER", "RESOLVED"}


def _signal_id(payload: dict[str, Any]) -> str:
    identity = {key: payload.get(key) for key in ("run_id", "agent", "created_at_utc", "action", "horizon", "anchor_date", "anchor_price")}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sig_" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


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
        for name, value in (("range_low", self.range_low), ("range_high", self.range_high), ("anchor_price", self.anchor_price)):
            if not _is_number(value) or float(value) <= 0:
                errors.append(f"{name} must be a positive finite number")
        if _is_number(self.range_low) and _is_number(self.range_high) and self.range_low > self.range_high:
            errors.append("expected range must contain positive low <= high")
        if not _is_number(self.agent_confidence) or not 0 <= float(self.agent_confidence) <= 1:
            errors.append("agent_confidence must be between 0 and 1")
        if not isinstance(self.rationale_summary, str) or not self.rationale_summary.strip():
            errors.append("rationale_summary is required")
        if not isinstance(self.failure_condition, str) or not self.failure_condition.strip():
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


@dataclass(frozen=True)
class SignalCandidate:
    """Normalized candidate before strict ResearchSignal validation."""

    payload: dict[str, Any]
    source_path: str | None
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


@dataclass(frozen=True)
class PartialSignalCandidate(SignalCandidate):
    """Diagnostic-only candidate; it is never eligible for paper execution."""

    missing_required_fields: list[str]

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.payload)
        payload["missing_required_fields"] = list(self.missing_required_fields)
        payload["paper_execution_allowed"] = False
        return payload


@dataclass(frozen=True)
class NoActionDecision:
    """A non-trading decision note, intentionally not a ResearchSignal."""

    reason: str
    source_path: str | None
    mode: str
    paper_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": "NO_ACTION",
            "reason": self.reason,
            "source_path": self.source_path,
            "mode": self.mode,
            "paper_execution_allowed": False,
        }


@dataclass(frozen=True)
class SignalExtractionResult:
    """Audit result for extraction; partial candidates are never paper-eligible."""

    status: str
    mode: str
    source_path: str | None
    signal: ResearchSignal | None
    candidate: SignalCandidate | NoActionDecision | None
    validation_errors: list[str]
    missing_required_fields: list[str]
    paper_execution_allowed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "mode": self.mode,
            "source_path": self.source_path,
            "candidate": self.candidate.to_dict() if self.candidate else None,
            "validation_errors": self.validation_errors,
            "missing_required_fields": self.missing_required_fields,
            "paper_execution_allowed": self.paper_execution_allowed,
            "reason": self.reason,
            "signal_id": self.signal.signal_id if self.signal else None,
        }


def _partial_candidate(payload: dict[str, Any]) -> dict[str, Any] | None:
    action = payload.get("action") or payload.get("decision")
    if action not in ACTIONS:
        return None
    expected = payload.get("expected_range") or payload.get("price_range") or payload.get("range")
    if not isinstance(expected, dict):
        return {"action": action}
    low = expected.get("low", expected.get("min"))
    high = expected.get("high", expected.get("max"))
    return {
        "action": action,
        "expected_range": {"low": low, "high": high},
        **{key: payload[key] for key in ("horizon", "anchor_date", "anchor_price", "agent_confidence", "confidence", "rationale_summary", "rationale", "failure_condition") if key in payload},
    }


def _missing_fields(raw: dict[str, Any]) -> list[str]:
    expected = raw.get("expected_range")
    required = ("action", "horizon", "anchor_date", "anchor_price", "agent_confidence", "rationale_summary", "failure_condition")
    missing = [key for key in required if raw.get(key) is None or raw.get(key) == ""]
    if not isinstance(expected, dict) or expected.get("low") is None or expected.get("high") is None:
        missing.append("expected_range.low/high")
    return missing


def _build_signal(raw: dict[str, Any], *, run_id: str, agent: str, created_at_utc: str) -> ResearchSignal:
    expected = raw.get("expected_range")
    base = {
        "run_id": run_id,
        "agent": agent,
        "created_at_utc": created_at_utc,
        "action": raw.get("action"),
        "horizon": raw.get("horizon"),
        "anchor_date": raw.get("anchor_date"),
        "anchor_price": raw.get("anchor_price"),
    }
    return ResearchSignal(
        signal_id=_signal_id(base),
        **base,
        range_low=expected.get("low") if isinstance(expected, dict) else None,
        range_high=expected.get("high") if isinstance(expected, dict) else None,
        agent_confidence=raw.get("agent_confidence"),
        rationale_summary=raw.get("rationale_summary"),
        evidence=raw.get("evidence", []),
        failure_condition=raw.get("failure_condition"),
        data_gaps=raw.get("data_gaps", []),
        status=raw.get("status", "PROPOSED"),
        entry_price=raw.get("entry_price"),
        take_profit=raw.get("take_profit"),
        stop_loss=raw.get("stop_loss"),
        market_regime=raw.get("market_regime"),
    )


def extract_signal_from_payload(payload: dict[str, Any], *, run_id: str, agent: str, created_at_utc: str) -> SignalExtractionResult:
    """Extract and classify a candidate without turning incomplete data into a trade."""
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    locations = [
        ("metrics.experimental_signal", metrics.get("experimental_signal") if isinstance(metrics, dict) else None, "canonical"),
        ("experimental_signal", payload.get("experimental_signal") if isinstance(payload, dict) else None, "fallback"),
        ("signal", payload.get("signal") if isinstance(payload, dict) else None, "fallback"),
        ("trading_signal", payload.get("trading_signal") if isinstance(payload, dict) else None, "fallback"),
    ]
    raw = next(((path, value, mode) for path, value, mode in locations if isinstance(value, dict)), None)
    if raw is None:
        candidate = _partial_candidate(payload) if isinstance(payload, dict) else None
        if candidate:
            missing = _missing_fields(candidate)
            if candidate.get("action") == "NO_ACTION":
                decision = NoActionDecision("agent explicitly supplied NO_ACTION without a complete tradable range", None, "partial")
                return SignalExtractionResult("no_action", "partial", None, None, decision, [], missing, False, decision.reason)
            return SignalExtractionResult("partial", "partial", None, None, PartialSignalCandidate(candidate, None, "partial", missing), [], missing, False, "signal fields were found but no complete signal object was supplied")
        return SignalExtractionResult("no_signal", "none", None, None, None, [], [], False, "no supported signal structure found")

    source_path, candidate, mode = raw
    missing = _missing_fields(candidate)
    if missing:
        if candidate.get("action") == "NO_ACTION":
            decision = NoActionDecision("agent explicitly supplied NO_ACTION without a complete tradable range", source_path, mode)
            return SignalExtractionResult("no_action", mode, source_path, None, decision, [], missing, False, decision.reason)
        return SignalExtractionResult("partial", mode, source_path, None, PartialSignalCandidate(candidate, source_path, mode, missing), [], missing, False, "required signal fields are missing")
    try:
        signal = _build_signal(candidate, run_id=run_id, agent=agent, created_at_utc=created_at_utc)
        errors = signal.validate()
    except (TypeError, AttributeError) as exc:
        return SignalExtractionResult("rejected", mode, source_path, None, SignalCandidate(candidate, source_path, mode), [str(exc)], [], False, "signal could not be normalized")
    if errors:
        return SignalExtractionResult("rejected", mode, source_path, None, SignalCandidate(candidate, source_path, mode), errors, [], False, "complete candidate failed strict validation")
    return SignalExtractionResult("success", mode, source_path, signal, SignalCandidate(candidate, source_path, mode), [], [], True, "validated canonical or fallback signal")


def signal_from_payload(payload: dict[str, Any], *, run_id: str, agent: str, created_at_utc: str) -> ResearchSignal | None:
    """Backward-compatible strict API: return only a paper-eligible signal."""
    result = extract_signal_from_payload(payload, run_id=run_id, agent=agent, created_at_utc=created_at_utc)
    return result.signal if result.paper_execution_allowed else None
