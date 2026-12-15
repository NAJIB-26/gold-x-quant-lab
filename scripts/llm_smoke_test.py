"""Exercise a real tool round-trip through the configured LLM router.

The script never prints or persists API keys. It exits zero for PASS or BLOCKED so
main.py can turn an unavailable external dependency into an auditable RESOURCE_REQUEST.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_router import FallbackLLM, configured_provider_names, tool_capable_provider_names


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _blocked(path: Path, reason: str, **extra: Any) -> int:
    payload = {
        "schema_version": "llm_smoke_v2",
        "status": "BLOCKED",
        "generated_at_utc": _now(),
        "provider_order": os.getenv("LLM_PROVIDER_ORDER", "openrouter"),
        "configured_providers": configured_provider_names(),
        "tool_capable_providers": tool_capable_provider_names(),
        "reason": reason,
        **extra,
    }
    _write(path, payload)
    print(f"LLM_SMOKE_TEST: BLOCKED: {reason}")
    return 0


def run(output: Path) -> int:
    capable = tool_capable_provider_names()
    if not capable:
        return _blocked(output, "no configured tool-capable LLM provider")

    tool = {
        "type": "function",
        "function": {
            "name": "smoke_echo",
            "description": "Return the supplied test value.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }
    observed: list[str] = []

    def smoke_echo(value: str) -> str:
        observed.append(value)
        return json.dumps({"value": value}, ensure_ascii=False)

    llm = FallbackLLM(timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "90")))
    try:
        content = llm.call(
            "Call smoke_echo with value smoke-ok, then summarize the returned value.",
            tools=[tool],
            available_functions={"smoke_echo": smoke_echo},
            tool_choice={"type": "function", "function": {"name": "smoke_echo"}},
        )
    except Exception as exc:
        return _blocked(
            output,
            f"router_tool_roundtrip_failed:{type(exc).__name__}:{str(exc)[:500]}",
            provider=llm.last_provider,
            model=llm.last_model,
            provider_errors=llm.last_errors,
        )

    if observed != ["smoke-ok"]:
        return _blocked(
            output,
            "configured provider did not execute the expected tool exactly once",
            provider=llm.last_provider,
            model=llm.last_model,
            observed_calls=len(observed),
        )
    if not isinstance(content, str) or not content.strip():
        return _blocked(output, "tool round-trip returned empty assistant content", provider=llm.last_provider)

    payload = {
        "schema_version": "llm_smoke_v2",
        "status": "PASS",
        "generated_at_utc": _now(),
        "provider": llm.last_provider,
        "requested_model": llm.last_model,
        "provider_order": os.getenv("LLM_PROVIDER_ORDER", "openrouter"),
        "tool_name": "smoke_echo",
        "tool_rounds": 1,
        "tool_executed": True,
        "content_length": len(content.strip()),
    }
    _write(output, payload)
    print(f"LLM_SMOKE_TEST: PASS: provider={llm.last_provider}, model={llm.last_model}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/llm_smoke_test.json")
    args = parser.parse_args()
    raise SystemExit(run(Path(args.output)))
