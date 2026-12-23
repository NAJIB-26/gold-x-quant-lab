"""Strict typed contracts for agent outputs that are not DATA/AUDIT/etc. gates."""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


class ResourceRequest(StrictModel):
    resource: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    required_for: str = Field(min_length=1)


class EvidenceItem(StrictModel):
    type: Literal["dataset", "tool_result", "file", "metric", "assumption"]
    description: str = Field(min_length=1)
    path: str | None
    value: Any


class Hypothesis(StrictModel):
    id: str = Field(min_length=1)
    target: str = Field(min_length=1)
    horizon: str = Field(min_length=1)
    expected_sign: Literal["positive", "negative", "mixed", "nonlinear", "unknown"]
    failure_condition: str = Field(min_length=1)


class EconomistPayload(StrictModel):
    schema_version: Literal["agent_payload_v1"]
    agent: Literal["economist"]
    status: Literal["PASS", "BLOCKED", "FAIL"]
    summary: str = Field(min_length=1)
    hypotheses: list[Hypothesis] = Field(max_length=5)
    metrics: dict[str, Any]
    evidence: list[EvidenceItem]
    blocking_reasons: list[str]
    resource_requests: list[ResourceRequest]

    @model_validator(mode="after")
    def blocked_needs_reason(self):
        if self.status == "PASS" and not self.hypotheses:
            raise ValueError("PASS requires at least one hypothesis")
        if self.status in {"BLOCKED", "FAIL"} and not self.blocking_reasons:
            raise ValueError("BLOCKED/FAIL requires blocking_reasons")
        return self


class QuantExperiment(StrictModel):
    method: str = Field(min_length=1)
    target: str = Field(min_length=1)
    horizon: str = Field(min_length=1)
    validation_plan: str = Field(min_length=1)
    code_or_artifact: str = Field(min_length=1)
    metrics: dict[str, Any]
    limitations: list[str]


class QuantPayload(StrictModel):
    schema_version: Literal["agent_payload_v1"]
    agent: Literal["quant_researcher"]
    status: Literal["PASS", "BLOCKED", "FAIL"]
    summary: str = Field(min_length=1)
    experiment: QuantExperiment
    metrics: dict[str, Any]
    evidence: list[EvidenceItem]
    blocking_reasons: list[str]
    resource_requests: list[ResourceRequest]

    @model_validator(mode="after")
    def blocked_needs_reason(self):
        if self.status in {"BLOCKED", "FAIL"} and not self.blocking_reasons:
            raise ValueError("BLOCKED/FAIL requires blocking_reasons")
        return self


EVENT_TYPES = ("GEOPOLITICAL", "CENTRAL_BANK", "MACRO_DATA", "OTHER_GOLD_DRIVER")
EVENT_HORIZONS = ("1d", "1w", "1m", "3m")
# Gold-only scope: equity, sales or earnings analysis is rejected, not interpreted.
OUT_OF_SCOPE_TERMS = (
    "stock", "shares", "equity", "equities", "earnings", "sales", "revenue", "ipo",
    "nasdaq", "s&p", "dow jones",
)


class EventItem(StrictModel):
    event_type: Literal["GEOPOLITICAL", "CENTRAL_BANK", "MACRO_DATA", "OTHER_GOLD_DRIVER"]
    title: str = Field(min_length=1, max_length=120)
    impact_coefficient: float = Field(ge=-1.0, le=1.0)
    volatility_adjustment_pct: float = Field(ge=-50.0, le=200.0)
    horizon: Literal["1d", "1w", "1m", "3m"]
    confidence: Literal["low", "medium", "high"]
    priced_in: Literal["NOT_PRICED", "PARTIALLY_PRICED", "FULLY_PRICED"]
    phase: Literal["PRE_EVENT", "EVENT_DAY", "POST_EVENT"]
    rationale: str = Field(min_length=1, max_length=200)
    source_ref: str = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def priced_in_limits_direction(self):
        # The coefficient measures the expected SURPRISE, not the event: what markets already
        # price in cannot move the price again in the same direction.
        cap = {"NOT_PRICED": 1.0, "PARTIALLY_PRICED": 0.5, "FULLY_PRICED": 0.1}[self.priced_in]
        if abs(self.impact_coefficient) > cap:
            raise ValueError(
                f"impact_coefficient {self.impact_coefficient} exceeds {cap} for {self.priced_in} events"
            )
        return self

    @model_validator(mode="after")
    def gold_scope_only(self):
        text = f"{self.title} {self.rationale}".lower()
        hits = [term for term in OUT_OF_SCOPE_TERMS if re.search(rf"\b{re.escape(term)}", text)]
        if hits:
            raise ValueError("event is outside gold-price scope: " + ", ".join(hits))
        return self


class EventAnalystPayload(StrictModel):
    schema_version: Literal["agent_payload_v1"]
    agent: Literal["event_analyst"]
    status: Literal["PASS", "BLOCKED", "FAIL"]
    summary: str = Field(min_length=1)
    events: list[EventItem] = Field(max_length=6)
    metrics: dict[str, Any]
    evidence: list[EvidenceItem]
    blocking_reasons: list[str]
    resource_requests: list[ResourceRequest]

    @model_validator(mode="after")
    def blocked_needs_reason(self):
        if self.status in {"BLOCKED", "FAIL"} and not self.blocking_reasons:
            raise ValueError("BLOCKED/FAIL requires blocking_reasons")
        if self.status == "PASS" and not self.evidence:
            raise ValueError("PASS requires evidence from the event tools")
        return self


AGENT_PAYLOAD_MODELS = {
    "event_analyst": EventAnalystPayload,
    "economist": EconomistPayload,
    "quant": QuantPayload,
}


def validate_non_gate_agent_payload(agent_key: str, payload: Any) -> list[str]:
    """Return deterministic schema errors; never calls an LLM or coerces types."""
    model = AGENT_PAYLOAD_MODELS.get(agent_key)
    if model is None:
        return [f"no non-gate contract is registered for {agent_key}"]
    try:
        model.model_validate(payload)
    except ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in error['loc']) or 'payload'}: {error['msg']}"
            for error in exc.errors(include_url=False)
        ]
    return []
