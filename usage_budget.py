"""Run-level request and token budget shared by all agents in one workflow run.

The daily cross-run reservation is managed by scripts/daily_budget.py. This
module guards each provider request and records usage locally without calling
an LLM or another metered inference endpoint.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any


class BudgetExceeded(RuntimeError):
    """Raised before an API call when the run's reserved budget is exhausted."""


def estimate_tokens(value: Any) -> int:
    """Conservative UTF-8 byte estimate used only when provider usage is absent."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return max(1, math.ceil(len(text.encode("utf-8")) / 2))


def _int_or_zero(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


class RunUsageBudget:
    """Mutable per-run ledger; one instance is shared by the router in a process."""

    def __init__(self, ledger_path: str | os.PathLike[str]):
        self.path = Path(ledger_path)
        self.lock = threading.RLock()
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        if self.data.get("schema_version") != "daily_llm_budget_v1":
            raise RuntimeError("Unsupported daily LLM budget ledger schema.")
        self._pending: dict[str, dict[str, Any]] = {}
        self._sequence = 0

    def before_request(self, provider: str, model: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Reserve prompt plus maximum completion tokens before sending the request."""
        with self.lock:
            if provider not in self.data.get("providers", {}):
                raise BudgetExceeded(f"No daily reservation exists for provider {provider}.")
            provider_entry = self.data["providers"][provider]
            run_limits = provider_entry.get("limits", {}).get("run", {})
            usage = provider_entry.setdefault("usage", {})
            requests_cap = _int_or_zero(run_limits.get("requests"))
            token_cap = _int_or_zero(run_limits.get("tokens"))
            requests_used = _int_or_zero(usage.get("requests"))
            if requests_cap and requests_used >= requests_cap:
                raise BudgetExceeded(f"{provider} reached its reserved per-run request cap ({requests_cap}).")

            prompt_tokens = estimate_tokens({
                "messages": payload.get("messages", []),
                "tools": payload.get("tools", []),
            })
            output_tokens = _int_or_zero(payload.get("max_tokens"))
            reservation_tokens = prompt_tokens + output_tokens
            pending_tokens = _int_or_zero(provider_entry.get("pending_tokens"))
            used_tokens = _int_or_zero(usage.get("input_tokens")) + _int_or_zero(usage.get("output_tokens"))
            if token_cap and used_tokens + pending_tokens + reservation_tokens > token_cap:
                raise BudgetExceeded(
                    f"{provider} request would exceed its reserved per-run token cap ({token_cap})."
                )

            self._sequence += 1
            reservation = {
                "id": str(self._sequence),
                "provider": provider,
                "model": model,
                "prompt_tokens_estimated": prompt_tokens,
                "max_output_tokens": output_tokens,
                "reserved_tokens": reservation_tokens,
            }
            self._pending[reservation["id"]] = reservation
            usage["requests"] = requests_used + 1
            provider_entry["pending_tokens"] = pending_tokens + reservation_tokens
            model_usage = usage.setdefault("models", {}).setdefault(model, {
                "requests": 0, "input_tokens": 0, "output_tokens": 0, "pending_tokens": 0,
            })
            model_usage["requests"] += 1
            model_usage["pending_tokens"] = _int_or_zero(model_usage.get("pending_tokens")) + reservation_tokens
            self._save()
            return reservation

    def record_response(self, reservation: dict[str, Any], response: Any) -> None:
        """Record provider usage, falling back to a local estimate if absent."""
        try:
            body = response.json()
        except (ValueError, AttributeError):
            body = {}
        if not isinstance(body, dict):
            body = {}
        usage_payload = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        has_prompt = "prompt_tokens" in usage_payload or "input_tokens" in usage_payload
        has_completion = "completion_tokens" in usage_payload or "output_tokens" in usage_payload
        prompt = _int_or_zero(usage_payload.get("prompt_tokens", usage_payload.get("input_tokens")))
        completion = _int_or_zero(usage_payload.get("completion_tokens", usage_payload.get("output_tokens")))
        if not has_prompt:
            prompt = reservation["prompt_tokens_estimated"]
        if not has_completion:
            completion = 0 if getattr(response, "status_code", 500) >= 400 else estimate_tokens(
                self._response_content(body)
            ) if self._response_content(body) else 0
        headers = getattr(response, "headers", {}) or {}
        rate_limit_headers = {
            name: str(headers[name])
            for name in (
                "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                "x-ratelimit-reset-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens", "retry-after",
            )
            if name in headers
        }
        actual_model = str(body.get("model") or reservation["model"])
        self._settle(
            reservation, prompt, completion,
            estimated=not (has_prompt and has_completion),
            rate_limit_headers=rate_limit_headers,
            actual_model=actual_model,
        )

    def record_network_error(self, reservation: dict[str, Any]) -> None:
        """Charge a failed transport conservatively; the provider may have processed it."""
        self._settle(
            reservation,
            reservation["prompt_tokens_estimated"],
            reservation["max_output_tokens"],
            estimated=True,
        )

    @staticmethod
    def _response_content(body: dict[str, Any]) -> Any:
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message") or {}
        return {
            "content": message.get("content", ""),
            "tool_calls": message.get("tool_calls", []),
        }

    def _settle(
        self, reservation: dict[str, Any], prompt: int, completion: int, *,
        estimated: bool, rate_limit_headers: dict[str, str] | None = None,
        actual_model: str | None = None,
    ) -> None:
        with self.lock:
            pending = self._pending.pop(reservation["id"], None)
            if pending is None:
                return
            entry = self.data["providers"][reservation["provider"]]
            entry["pending_tokens"] = max(
                0, _int_or_zero(entry.get("pending_tokens")) - reservation["reserved_tokens"]
            )
            usage = entry.setdefault("usage", {})
            if rate_limit_headers:
                entry["last_rate_limit_headers"] = rate_limit_headers
            usage["input_tokens"] = _int_or_zero(usage.get("input_tokens")) + prompt
            usage["output_tokens"] = _int_or_zero(usage.get("output_tokens")) + completion
            if estimated:
                usage["estimated_calls"] = _int_or_zero(usage.get("estimated_calls")) + 1
            models = usage.setdefault("models", {})
            requested_model = models.setdefault(reservation["model"], {
                "requests": 0, "input_tokens": 0, "output_tokens": 0, "pending_tokens": 0,
            })
            requested_model["pending_tokens"] = max(
                0, _int_or_zero(requested_model.get("pending_tokens")) - reservation["reserved_tokens"]
            )
            actual_model = actual_model or reservation["model"]
            model_usage = models.setdefault(actual_model, {
                "requests": 0, "input_tokens": 0, "output_tokens": 0, "pending_tokens": 0,
            })
            if actual_model != reservation["model"]:
                requested_model["requests"] = max(0, _int_or_zero(requested_model.get("requests")) - 1)
                model_usage["requests"] = _int_or_zero(model_usage.get("requests")) + 1
            model_usage["input_tokens"] += prompt
            model_usage["output_tokens"] += completion
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                json.dump(self.data, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
                temporary = Path(handle.name)
            temporary.replace(self.path)
        except OSError:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise


_CACHE: dict[str, RunUsageBudget] = {}
_CACHE_LOCK = threading.Lock()


def load_current_usage_budget() -> RunUsageBudget | None:
    """Load the workflow's local ledger, or stay disabled for non-Actions runs."""
    raw_path = os.getenv("LLM_DAILY_BUDGET_FILE", "").strip()
    required = os.getenv("LLM_DAILY_BUDGET_REQUIRED", "false").strip().lower() == "true"
    if not raw_path:
        if required:
            raise RuntimeError("LLM_DAILY_BUDGET_FILE is required but was not configured.")
        return None
    path = Path(raw_path)
    if not path.exists():
        if required:
            raise RuntimeError("Daily LLM budget ledger is missing; refusing to call a provider.")
        return None
    cache_key = str(path.resolve())
    with _CACHE_LOCK:
        if cache_key not in _CACHE:
            _CACHE[cache_key] = RunUsageBudget(path)
        return _CACHE[cache_key]
