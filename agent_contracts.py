"""Strict typed contracts for agent outputs that are not DATA/AUDIT/etc. gates."""
from __future__ import annotations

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


AGENT_PAYLOAD_MODELS = {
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
