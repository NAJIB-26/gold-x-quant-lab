"""Run a bounded OpenRouter tool-calling smoke test and write an auditable result.

The script never prints or persists API keys. It exits zero for PASS or BLOCKED so
main.py can turn a failed external dependency into an auditable RESOURCE_REQUEST.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests



def _now() -> str:
    return datetime.now(timezone.utc).isoformat()



def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")



def _blocked(path: Path, reason: str, **extra: Any) -> int:
    payload = {
        "schema_version": "llm_smoke_v1",
        "status": "BLOCKED",
        "generated_at_utc": _now(),
        "provider": "openrouter",
        "requested_model": os.getenv("MODEL_OPENROUTER", ""),
        "reason": reason,
        **extra,
    }
    _write(path, payload)
    print(f"LLM_SMOKE_TEST: BLOCKED: {reason}")
    return 0


def _http_reason(response: requests.Response, stage: str) -> tuple[str, dict[str, Any]]:
    """Return bounded provider diagnostics without persisting headers or secrets."""
    detail: dict[str, Any] = {"http_status": response.status_code}
    try:
        body = response.json()
        error = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(error, dict):
            for key in ("code", "type", "message"):
                if error.get(key) is not None:
                    detail[key] = str(error[key])[:500]
        else:
            detail["message"] = str(error)[:500]
    except ValueError:
        detail["message"] = response.text[:500].replace("\n", " ")
    return f"{stage}_http_{response.status_code}", detail



def _find_model(api_key: str, requested: str) -> tuple[dict[str, Any] | None, str | None]:
    auto = not requested or requested.lower() in {"auto", "free", "openrouter/free"}
    try:
        response = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        if response.status_code >= 400:
            return None, f"catalog_http_{response.status_code}"
        items = response.json().get("data", [])
        for item in items:
            if auto:
                pricing = item.get("pricing") or {}
                supported = set(item.get("supported_parameters") or [])
                try:
                    is_free = float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0
                except (TypeError, ValueError):
                    is_free = False
                if is_free and {"tools", "tool_choice"} & supported:
                    return item, None
            elif item.get("id") == requested:
                return item, None
        return None, "free_tool_model_not_found" if auto else "model_not_found"
    except (requests.RequestException, ValueError, TypeError) as exc:
        return None, f"catalog_error:{type(exc).__name__}"



def run(output: Path) -> int:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model = os.getenv("MODEL_OPENROUTER", "auto").strip()
    order = os.getenv("LLM_PROVIDER_ORDER", "openrouter").split(",")
    if not key:
        return _blocked(output, "OPENROUTER_API_KEY is not configured")
    if order[0].strip().lower() != "openrouter":
        return _blocked(output, "smoke test requires openrouter as the first provider", provider_order=order)

    model_metadata, catalog_error = _find_model(key, model)
    if catalog_error:
        return _blocked(output, catalog_error)
    if model_metadata is not None and model.lower() in {"auto", "free", "openrouter/free"}:
        model = str(model_metadata["id"])
    if model_metadata is not None:
        supported = set(model_metadata.get("supported_parameters") or [])
        required = {"tools", "tool_choice"}
        if not required.issubset(supported):
            return _blocked(output, "model lacks required tool parameters", supported_parameters=sorted(supported))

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
    messages = [{"role": "user", "content": "Call smoke_echo with value smoke-ok, then summarize the result."}]
    request_body = {
        "model": model,
        "messages": messages,
        "tools": [tool],
        "tool_choice": {"type": "function", "function": {"name": "smoke_echo"}},
        "temperature": 0,
        "max_tokens": 256,
    }
    common = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "X-OpenRouter-Title": "gold-x-quant-lab-smoke-test",
    }
    try:
        first = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=common,
            json=request_body,
            timeout=60,
        )
        if first.status_code >= 400:
            reason, detail = _http_reason(first, "first_request")
            return _blocked(output, reason, provider_error=detail)
        first_body = first.json()
        first_message = (first_body.get("choices") or [])[0]["message"]
        tool_calls = first_message.get("tool_calls") or []
        if not tool_calls:
            return _blocked(output, "first response contained no tool_calls")

        followup = [*messages, first_message]
        for call in tool_calls:
            function = call.get("function") or {}
            if function.get("name") != "smoke_echo":
                return _blocked(output, "unexpected tool name in first response")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                return _blocked(output, "tool arguments were not valid JSON")
            followup.append({
                "role": "tool",
                "tool_call_id": call.get("id", "smoke-call"),
                "name": "smoke_echo",
                "content": json.dumps({"value": arguments.get("value", "")}, ensure_ascii=False),
            })

        second = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=common,
            json={
                "model": model,
                "messages": followup,
                "tools": [tool],
                "temperature": 0,
                "max_tokens": 256,
            },
            timeout=60,
        )
        if second.status_code >= 400:
            reason, detail = _http_reason(second, "second_request")
            return _blocked(output, reason, provider_error=detail)
        second_body = second.json()
        second_message = (second_body.get("choices") or [])[0]["message"]
        content = second_message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            return _blocked(output, "second response contained empty content")

        payload = {
            "schema_version": "llm_smoke_v1",
            "status": "PASS",
            "generated_at_utc": _now(),
            "provider": "openrouter",
            "requested_model": model,
            "resolved_model_first": first_body.get("model", model),
            "resolved_model_second": second_body.get("model", model),
            "first_status_code": first.status_code,
            "second_status_code": second.status_code,
            "tool_name": "smoke_echo",
            "tool_rounds": 1,
            "content_length": len(content.strip()),
        }
        _write(output, payload)
        print(f"LLM_SMOKE_TEST: PASS: {payload['resolved_model_second']}")
        return 0
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        return _blocked(output, f"request_error:{type(exc).__name__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/llm_smoke_test.json")
    args = parser.parse_args()
    raise SystemExit(run(Path(args.output)))
