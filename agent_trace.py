"""Auditable summaries of agent handoffs; never exposes private chain-of-thought."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from research_signals import extract_signal_from_payload

AGENT_ORDER = (
    "Economist", "Data Engineer", "Event Analyst", "Quant Researcher", "Code Auditor",
    "Professional Trader", "Risk Manager", "Devil's Advocate", "CIO",
)
TEXT_ALLOWED_AGENTS = {"Economist"}
GATE_REQUIRED_FIELDS = ("status", "summary")
NEXT_AGENT = dict(zip(AGENT_ORDER, (*AGENT_ORDER[1:], "Final deterministic orchestrator")))


def _parse_payload(raw: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _tools(payload: dict[str, Any] | None, raw: str) -> list[str]:
    tools: list[str] = []
    for item in (payload or {}).get("evidence", []):
        if isinstance(item, dict):
            description = str(item.get("description", ""))
            if item.get("type") in {"tool_result", "dataset"} or "tool" in description.lower():
                tools.append(description)
    for name in ("fetch_fred_series", "fetch_twelve_data_time_series", "validate_time_order_and_missingness", "audit_python_code", "check_trading_costs", "check_risk_gate"):
        if name in raw and name not in tools:
            tools.append(name)
    return tools[:12]


def _record(agent: str, raw: str, index: int) -> dict[str, Any]:
    payload = _parse_payload(raw)
    if payload and agent not in TEXT_ALLOWED_AGENTS:
        missing_fields = [
            field
            for field in GATE_REQUIRED_FIELDS
            if not isinstance(payload.get(field), str) or not payload[field].strip()
        ]
        if missing_fields:
            payload = None
    if payload:
        status = str(payload.get("status", "UNSPECIFIED"))
        summary = str(payload.get("summary", "No structured summary supplied."))
        evidence = payload.get("evidence", [])
        evidence_items = [
            item.get("description", "") for item in evidence
            if isinstance(item, dict) and item.get("description")
        ]
        resources = payload.get("resource_requests", [])
        missing = [
            {"resource": item.get("resource", "unknown"), "reason": item.get("reason", "")}
            for item in resources if isinstance(item, dict)
        ]
        blockers = [str(item) for item in payload.get("blocking_reasons", [])]
        decision = status
        certainty = "high" if status == "PASS" and evidence_items else "blocked" if status in {"BLOCKED", "FAIL", "NO_GO"} else "review"
        metrics = payload.get("metrics", {})
        tools = _tools(payload, raw)
        extraction = extract_signal_from_payload(
            payload,
            run_id=str(payload.get("run_id", "unknown")),
            agent=agent,
            created_at_utc=str(payload.get("generated_at_utc", "1970-01-01T00:00:00+00:00")),
        )
        signal = extraction.signal
    else:
        clean = " ".join(raw.split())
        summary = clean[:700] if clean else "No output was returned."
        if agent == "Data Engineer" and clean and "{" not in clean:
            # One-line note only; DATA_GATE itself is computed deterministically
            # by data_gate.py from the saved files.
            decision = "DATA_GATE_COMPUTED"
            certainty = "review"
            evidence_items, missing, blockers, metrics = [], [], [], {}
        elif agent in TEXT_ALLOWED_AGENTS and clean:
            decision = "HYPOTHESIS_REGISTER"
            certainty = "review"
            evidence_items, missing, blockers, metrics = [], [], [], {}
        else:
            decision = "UNSTRUCTURED_OUTPUT"
            certainty = "blocked"
            evidence_items, missing, blockers, metrics = [], [], ["Output did not contain a valid structured object."], {}
        tools = _tools(None, raw)
        signal = None
        extraction = extract_signal_from_payload({}, run_id="unknown", agent=agent, created_at_utc="1970-01-01T00:00:00+00:00")
    return {
        "agent": agent,
        "stage": index + 1,
        "summary": summary,
        "evidence": evidence_items[:12],
        "decision": decision,
        "certainty": certainty,
        "tools_used": tools,
        "data_gaps": missing,
        "blocking_reasons": blockers[:12],
        "metrics": metrics if isinstance(metrics, dict) else {},
        "handoff_to": NEXT_AGENT[agent],
        "next_step": f"Pass validated summary and unresolved requests to {NEXT_AGENT[agent]}." if NEXT_AGENT[agent] != "Final deterministic orchestrator" else "Compute the final decision from validated gate files.",
        "experimental_signal": signal.to_dict() if signal and not signal.validate() else None,
        "signal_extraction": extraction.to_dict(),
    }


def _not_run_record(agent: str, index: int) -> dict[str, Any]:
    return {
        "agent": agent,
        "stage": index + 1,
        "summary": "Not run: an earlier stage stopped the workflow.",
        "evidence": [],
        "decision": "NOT_RUN",
        "certainty": "blocked",
        "tools_used": [],
        "data_gaps": [],
        "blocking_reasons": [],
        "metrics": {},
        "handoff_to": NEXT_AGENT[agent],
        "next_step": "Resume the run after the failed stage is fixed.",
        "experimental_signal": None,
        "signal_extraction": {},
    }


def build_agent_trace(
    raw_outputs: list[str],
    run_id: str,
    control_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    records = []
    for index, agent in enumerate(AGENT_ORDER):
        if index >= len(raw_outputs):
            # Never reached because an earlier stage stopped the run: not a failure of this agent.
            records.append(_not_run_record(agent, index))
            continue
        records.append(_record(agent, raw_outputs[index], index))
    return {
        "trace_schema_version": "agent_trace_v1",
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "disclosure_note": "Summaries contain auditable outputs and handoffs, not private chain-of-thought.",
        "control_config": control_config or {"purpose": "not_recorded"},
        "fields": ["summary", "evidence", "decision", "certainty", "tools_used", "data_gaps", "blocking_reasons", "next_step"],
        "agents": records,
    }


def normalize_agent_output(agent: str, raw_output: Any) -> dict[str, Any]:
    """Normalize one output using the same contract as the full trace builder."""
    index = AGENT_ORDER.index(agent) if agent in AGENT_ORDER else 0
    return _record(agent, str(raw_output or ""), index)


parse_agent_output = normalize_agent_output
