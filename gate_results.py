"""Structured, machine-readable gate results for the Gold X quant lab."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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


@dataclass
class Evidence:
    """A verifiable observation supporting a gate decision."""

    type: str
    description: str
    path: str | None = None
    value: Any = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceRequest:
    """A missing input that prevents a reliable gate decision."""

    resource: str
    reason: str
    required_for: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class GateResult:
    """Structured result emitted by one research gate."""

    gate: str
    status: str
    summary: str
    run_id: str
    metrics: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    blocking_reasons: list[str] = field(default_factory=list)
    resource_requests: list[ResourceRequest] = field(default_factory=list)
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "gate": self.gate,
            "status": self.status,
            "generated_at_utc": self.generated_at_utc,
            "run_id": self.run_id,
            "summary": self.summary,
            "metrics": self.metrics,
            "thresholds": self.thresholds,
            "evidence": [item.to_dict() for item in self.evidence],
            "blocking_reasons": self.blocking_reasons,
            "resource_requests": [item.to_dict() for item in self.resource_requests],
        }


def _as_dict(result: GateResult | Mapping[str, Any]) -> dict[str, Any]:
    return result.to_dict() if isinstance(result, GateResult) else dict(result)


def validate_gate_result(
    result: GateResult | Mapping[str, Any], expected_gate: str | None = None
) -> list[str]:
    """Return deterministic validation errors; an empty list means valid."""
    payload = _as_dict(result)
    errors: list[str] = []

    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version must be 1.0")
    gate = payload.get("gate")
    if gate not in GATE_NAMES:
        errors.append(f"gate must be one of {sorted(GATE_NAMES)}")
    if expected_gate and gate != expected_gate:
        errors.append(f"expected gate {expected_gate}, got {gate}")
    status = payload.get("status")
    if status not in STATUSES:
        errors.append(f"status must be one of {sorted(STATUSES)}")
    for field_name in ("run_id", "summary"):
        if not isinstance(payload.get(field_name), str) or not payload[field_name].strip():
            errors.append(f"{field_name} must be a non-empty string")
    for field_name in ("metrics", "thresholds"):
        if not isinstance(payload.get(field_name), dict):
            errors.append(f"{field_name} must be an object")
    for field_name in ("evidence", "blocking_reasons", "resource_requests"):
        if not isinstance(payload.get(field_name), list):
            errors.append(f"{field_name} must be an array")

    if status == "PASS" and not payload.get("evidence"):
        errors.append("PASS requires at least one evidence item")
    if status in {"FAIL", "BLOCKED", "NO_GO"} and not payload.get("blocking_reasons"):
        errors.append(f"{status} requires at least one blocking reason")

    for index, item in enumerate(payload.get("evidence", [])):
        if not isinstance(item, dict):
            errors.append(f"evidence[{index}] must be an object")
            continue
        if item.get("type") not in EVIDENCE_TYPES:
            errors.append(f"evidence[{index}].type is invalid")
        if not isinstance(item.get("description"), str) or not item["description"].strip():
            errors.append(f"evidence[{index}].description must be non-empty")

    for index, item in enumerate(payload.get("resource_requests", [])):
        if not isinstance(item, dict):
            errors.append(f"resource_requests[{index}] must be an object")
            continue
        for key in ("resource", "reason"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                errors.append(f"resource_requests[{index}].{key} must be non-empty")
    return errors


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
    """Parse one agent response, accepting JSON embedded in surrounding prose."""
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

    payload: dict[str, Any] | None = None
    parse_error = "invalid JSON"
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
            if isinstance(decoded, dict):
                decoded.setdefault("run_id", run_id)
                decoded.setdefault("schema_version", SCHEMA_VERSION)
                evidence = decoded.get("evidence")
                if isinstance(evidence, dict):
                    if isinstance(evidence.get("type"), str) and isinstance(evidence.get("description"), str):
                        decoded["evidence"] = [evidence]
                    else:
                        decoded["evidence"] = [
                            {
                                "type": "tool_result" if "tool" in str(key).lower() else "metric",
                                "description": f"{key}: {value}",
                            }
                            for key, value in evidence.items()
                        ]
                requests = decoded.get("resource_requests")
                if isinstance(requests, list):
                    decoded["resource_requests"] = [
                        item if isinstance(item, dict) else {"resource": str(item), "reason": str(item)}
                        for item in requests
                    ]
                errors = validate_gate_result(decoded, expected_gate=expected_gate)
                if not errors:
                    payload = decoded
                    break
                parse_error = "Agent JSON failed validation: " + "; ".join(errors)
        except json.JSONDecodeError as exc:
            parse_error = f"invalid JSON: {exc.msg}"
    if payload is None:
        return blocked_result(expected_gate, run_id, parse_error)
    return GateResult(
        gate=payload["gate"], status=payload["status"], summary=payload["summary"],
        run_id=payload["run_id"], generated_at_utc=payload["generated_at_utc"],
        schema_version=payload["schema_version"], metrics=payload["metrics"],
        thresholds=payload["thresholds"], evidence=[Evidence(**item) for item in payload["evidence"]],
        blocking_reasons=payload["blocking_reasons"],
        resource_requests=[ResourceRequest(**item) for item in payload["resource_requests"]],
    )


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
