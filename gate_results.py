"""Structured, machine-readable gate results for the Gold X quant lab."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT_DIR = Path("artifacts/gates")
GATE_NAMES = {
    "DATA_GATE",
    "AUDIT_GATE",
    "TRADING_GATE",
    "RISK_GATE",
    "STRESS_GATE",
    "CIO_GATE",
}
STATUSES = {"PASS", "FAIL", "BLOCKED", "NO_GO", "GO_FOR_FURTHER_RESEARCH"}
EVIDENCE_TYPES = {"file", "metric", "tool_result", "dataset", "code_reference"}


GateName = Literal[
    "DATA_GATE", "AUDIT_GATE", "TRADING_GATE", "RISK_GATE", "STRESS_GATE", "CIO_GATE"
]
GateStatus = Literal["PASS", "FAIL", "BLOCKED", "NO_GO", "GO_FOR_FURTHER_RESEARCH"]
NonEmptyString = Annotated[str, Field(min_length=1)]


class GateSchemaModel(BaseModel):
    """Base for local, deterministic schema validation; no LLM call is made."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


class Evidence(GateSchemaModel):
    """A verifiable observation supporting a gate decision."""

    type: Literal["file", "metric", "tool_result", "dataset", "code_reference"]
    description: NonEmptyString
    path: str | None = None
    value: Any = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ResourceRequest(GateSchemaModel):
    """A missing input that prevents a reliable gate decision."""

    resource: NonEmptyString
    reason: NonEmptyString
    required_for: str = ""

    def to_dict(self) -> dict[str, str]:
        return self.model_dump(mode="json")


class GateResult(GateSchemaModel):
    """Pydantic-validated result emitted by one research gate."""

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    gate: GateName
    status: GateStatus
    generated_at_utc: NonEmptyString = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    run_id: NonEmptyString
    summary: NonEmptyString
    metrics: dict[str, Any] = Field(default_factory=dict)
    thresholds: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    blocking_reasons: list[NonEmptyString] = Field(default_factory=list)
    resource_requests: list[ResourceRequest] = Field(default_factory=list)

    @field_validator("generated_at_utc")
    @classmethod
    def require_utc_timestamp(cls, value: str) -> str:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("must be an ISO-8601 UTC timestamp") from exc
        if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
            raise ValueError("must include a UTC timezone")
        return parsed.astimezone(timezone.utc).isoformat()

    @model_validator(mode="after")
    def require_evidence_or_blocker(self) -> "GateResult":
        if self.status == "PASS" and not self.evidence:
            raise ValueError("PASS requires at least one evidence item")
        if self.status in {"FAIL", "BLOCKED", "NO_GO"} and not self.blocking_reasons:
            raise ValueError(f"{self.status} requires at least one blocking reason")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


AGENT_GATE_REQUIRED_FIELDS = (
    "schema_version", "gate", "status", "generated_at_utc", "run_id", "summary",
    "metrics", "thresholds", "evidence", "blocking_reasons", "resource_requests",
)


def _as_dict(result: GateResult | Mapping[str, Any]) -> dict[str, Any]:
    return result.to_dict() if isinstance(result, GateResult) else dict(result)


def validate_gate_result(
    result: GateResult | Mapping[str, Any], expected_gate: str | None = None
) -> list[str]:
    """Validate locally with Pydantic; this function never calls or retries an LLM."""
    payload = _as_dict(result)
    if not isinstance(result, GateResult):
        missing = [field for field in AGENT_GATE_REQUIRED_FIELDS if field not in payload]
        if missing:
            return ["missing required fields: " + ", ".join(missing)]
    try:
        validated = GateResult.model_validate(payload)
    except ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in error['loc']) or 'result'}: {error['msg']}"
            for error in exc.errors(include_url=False)
        ]
    if expected_gate and validated.gate != expected_gate:
        return [f"expected gate {expected_gate}, got {validated.gate}"]
    return []


def assert_valid_gate_result(
    result: GateResult | Mapping[str, Any], expected_gate: str | None = None
) -> dict[str, Any]:
    payload = _as_dict(result)
    errors = validate_gate_result(payload, expected_gate=expected_gate)
    if errors:
        raise ValueError("Invalid gate result: " + "; ".join(errors))
    return payload


def blocked_result(
    gate: str,
    run_id: str,
    reason: str,
    resource: str | None = None,
    summary: str | None = None,
) -> GateResult:
    """Create a safe blocked result when an upstream output is missing/invalid."""
    requests = []
    if resource:
        requests.append(ResourceRequest(resource=resource, reason=reason, required_for=gate))
    return GateResult(
        gate=gate,
        status="BLOCKED",
        summary=summary or f"{gate} was blocked because reliable evidence was unavailable.",
        run_id=run_id,
        blocking_reasons=[reason],
        resource_requests=requests,
    )


def parse_gate_output(
    raw: str | None,
    expected_gate: str,
    run_id: str,
) -> GateResult:
    """Extract and validate gate JSON locally; malformed output fails closed without retry."""
    if not raw or not raw.strip():
        return blocked_result(expected_gate, run_id, "Agent returned no structured JSON output.")
    text = raw.strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.insert(0, fenced.group(1))
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            decoded, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            candidates.insert(0, text[index : index + end])

    parse_error = "invalid JSON"
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
            if isinstance(decoded, dict):
                missing = [field for field in AGENT_GATE_REQUIRED_FIELDS if field not in decoded]
                if missing:
                    parse_error = "missing required fields: " + ", ".join(missing)
                    continue
                errors = validate_gate_result(decoded, expected_gate=expected_gate)
                if not errors:
                    return GateResult.model_validate(decoded)
                parse_error = "Pydantic validation failed: " + "; ".join(errors)
        except json.JSONDecodeError as exc:
            parse_error = f"invalid JSON: {exc.msg}"
    return blocked_result(expected_gate, run_id, parse_error)


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_gate_result(
    result: GateResult | Mapping[str, Any], output_dir: str | os.PathLike[str] = DEFAULT_OUTPUT_DIR
) -> Path:
    """Validate and atomically save one gate JSON file."""
    payload = assert_valid_gate_result(result)
    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{payload['gate'].lower()}.json"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination_dir,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            temporary_path = Path(handle.name)
        temporary_path.replace(destination)
    except (OSError, TypeError, ValueError):
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return destination


def load_gate_result(path: str | os.PathLike[str], expected_gate: str | None = None) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return assert_valid_gate_result(payload, expected_gate=expected_gate)


def calculate_cio_decision(gates: Mapping[str, Mapping[str, Any]]) -> GateResult:
    """Make the approval decision from gate files, never from prose."""
    required = ("DATA_GATE", "AUDIT_GATE", "TRADING_GATE", "RISK_GATE", "STRESS_GATE")
    blocked = [name for name in required if name not in gates]
    non_pass = [name for name in required if name in gates and gates[name].get("status") != "PASS"]
    resource_requests = [
        request
        for name in required
        for request in gates.get(name, {}).get("resource_requests", [])
    ]
    blockers = [f"Missing gate file: {name}" for name in blocked]
    blockers.extend(f"{name} status is {gates[name].get('status')}" for name in non_pass)
    blockers.extend(
        f"Unresolved resource request: {item.get('resource', 'unknown')}"
        for item in resource_requests
    )
    if blockers:
        status = "NO_GO"
        summary = "Required research gates did not all pass; no approval is issued."
    else:
        status = "GO_FOR_FURTHER_RESEARCH"
        summary = "All required gates passed; continue research review before any deployment."
    evidence = [
        Evidence(type="file", description=f"Validated {name}", path=f"artifacts/gates/{name.lower()}.json")
        for name in required
        if name in gates
    ]
    return GateResult(
        gate="CIO_GATE", status=status, summary=summary, run_id=next(iter(gates.values())).get("run_id", "unknown"),
        metrics={"required_gates": len(required), "passed_gates": sum(1 for n in required if n in gates and gates[n].get("status") == "PASS")},
        thresholds={"required_status": "PASS"}, evidence=evidence, blocking_reasons=blockers,
        resource_requests=[ResourceRequest(**item) for item in resource_requests],
    )


def save_run_manifest(
    run_id: str,
    gate_paths: Mapping[str, str],
    cio: GateResult | Mapping[str, Any],
    output_path: str | os.PathLike[str] = "artifacts/run_manifest.json",
) -> Path:
    """Save a manifest that indexes all gate files and the deterministic CIO result."""
    cio_payload = assert_valid_gate_result(cio, expected_gate="CIO_GATE")
    blocking_gates: list[str] = []
    for name, path in gate_paths.items():
        if name == "CIO_GATE" or not path:
            continue
        try:
            gate_payload = load_gate_result(path, expected_gate=name)
            if gate_payload.get("status") != "PASS":
                blocking_gates.append(name)
        except (OSError, ValueError, json.JSONDecodeError):
            blocking_gates.append(name)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": cio_payload["status"],
        "blocking_gates": blocking_gates,
        "gates": dict(gate_paths),
        "cio_gate": "artifacts/gates/cio_gate.json",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, suffix=".tmp", delete=False) as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            temporary_path = Path(handle.name)
        temporary_path.replace(destination)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return destination
