"""Failover LLM for CrewAI using isolated OpenAI-compatible provider sessions.

Provider fallback is allowed only before a provider-specific tool conversation
starts. A tool-call conversation stays with the provider that created it; its
provider-specific assistant message must never be replayed to another provider.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import requests
from crewai import BaseLLM
from usage_budget import BudgetExceeded, load_current_usage_budget

DEFAULT_OPENROUTER_MODEL = "auto"
# "-latest" alias tracks the current free-tier Flash model without hard-coding a version.
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
# Ordered free-tier model chains, strongest first. Groq's free quota is per model
# (30 RPM / ~1K RPD / 8K TPM / 200K TPD each), so every extra model adds its own
# daily allowance. Llama and Qwen3-32B left the free tier in 2026.
DEFAULT_GROQ_MODELS = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
DEFAULT_GEMINI_MODELS = "gemini-flash-latest,gemini-flash-lite-latest"
# Groq serves tool-calling agents; Gemini covers JSON-only stages when Groq is
# rate-limited; OpenRouter free models are the last resort.
DEFAULT_PROVIDER_ORDER = "groq,gemini,openrouter"
OPENROUTER_MODELS_ENDPOINT = "https://openrouter.ai/api/v1/models"
DEFAULT_MAX_TOOL_ROUNDS = 4
DEFAULT_MAX_FREE_MODELS = 2  # each fallback model costs a request from a small daily free quota
MAX_PROVIDER_RETRIES = 2
MAX_RETRY_DELAY_SECONDS = 30
MAX_SAFE_INPUT_CHARS = 8000
MAX_SAFE_OUTPUT_TOKENS = 2048
# The observed Groq on-demand OTPM ceiling is 1,000 tokens. Leave headroom so
# tool-enabled requests are not rejected before generation by fixed-capacity checks.
MAX_GROQ_OUTPUT_TOKENS = 900
NON_CHAT_MODEL_MARKERS = (
    "whisper", "guard", "tts", "playai", "speech", "transcribe",
    "embedding", "moderation", "safety",
)


@dataclass(frozen=True)
class Provider:
    name: str
    endpoint: str
    key_env: str | None
    model_env: str
    default_model: str | None = None
    local: bool = False
    base_url_env: str | None = None
    supports_tools: bool = False


PROVIDERS = {
    # Gemini 3.x requires provider-native thought-signature round-tripping.
    # Keep native tools disabled until a dedicated Gemini adapter is used.
    "gemini": Provider(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "GEMINI_API_KEY",
        "MODEL_GEMINI",
        default_model=DEFAULT_GEMINI_MODELS,
        supports_tools=False,
    ),
    "groq": Provider(
        "groq", "https://api.groq.com/openai/v1/chat/completions",
        "GROQ_API_KEY", "MODEL_GROQ", default_model=DEFAULT_GROQ_MODELS, supports_tools=True,
    ),
    "openrouter": Provider(
        "openrouter",
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
        "MODEL_OPENROUTER",
        default_model=DEFAULT_OPENROUTER_MODEL,
        supports_tools=True,
    ),
    "cerebras": Provider("cerebras", "https://api.cerebras.ai/v1/chat/completions", "CEREBRAS_API_KEY", "MODEL_CEREBRAS"),
    "fcc": Provider(
        "fcc",
        "http://127.0.0.1:8082/v1/chat/completions",
        "FCC_API_KEY",
        "MODEL_FCC",
        local=True,
        base_url_env="FCC_BASE_URL",
    ),
    "ollama": Provider("ollama", "http://127.0.0.1:11434/v1/chat/completions", "OLLAMA_API_KEY", "MODEL_OLLAMA", local=True),
}

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _is_fixed_capacity_limit(response: requests.Response) -> bool:
    """Detect provider errors where the same request cannot fit a fixed limit."""
    detail = _response_detail(response)
    requested = re.search(r"requested\s+(\d+)", detail, re.IGNORECASE)
    limit = re.search(r"limit\s+(\d+)", detail, re.IGNORECASE)
    return bool(
        response.status_code == 429
        and requested
        and limit
        and int(requested.group(1)) > int(limit.group(1))
        and re.search(r"request too large|tokens? per minute|\b(?:otpm|tpm)\b", detail, re.IGNORECASE)
    )


class ProviderFailure(RuntimeError):
    """A provider-specific failure safe to hand off to the next provider."""



def split_models(value: str | None) -> list[str]:
    """Parse a comma-separated, ordered model list; duplicates and blanks are dropped."""
    models: list[str] = []
    for item in (value or "").split(","):
        item = item.strip()
        if item and item not in models:
            models.append(item)
    return models


def provider_models(provider: Provider) -> list[str]:
    """Ordered chat models for a provider: MODEL_* (comma list allowed) or its default chain."""
    configured = split_models(os.getenv(provider.model_env)) or split_models(provider.default_model)
    return [m for m in configured if not _looks_like_non_chat_model(m)] or configured


def _primary_model(provider: Provider) -> str | None:
    models = provider_models(provider)
    return models[0] if models else None


def _configured_providers() -> list[Provider]:
    order = os.getenv("LLM_PROVIDER_ORDER") or DEFAULT_PROVIDER_ORDER
    selected: list[Provider] = []
    for raw_name in order.split(","):
        name = raw_name.strip().lower()
        if not name or name not in PROVIDERS:
            continue
        provider = PROVIDERS[name]
        model = os.getenv(provider.model_env) or provider.default_model
        if not model:
            continue
        if provider.local:
            selected.append(provider)
        elif provider.key_env and os.getenv(provider.key_env):
            selected.append(provider)
    return selected


def _is_auto_openrouter_model(model: str | None) -> bool:
    return not model or model.strip().lower() in {"auto", "free", "openrouter/free"}


def _looks_like_non_chat_model(model: str | None) -> bool:
    normalized = (model or "").strip().lower()
    return any(marker in normalized for marker in NON_CHAT_MODEL_MARKERS)


def provider_supports_tools(provider: str, model: str | None = None) -> bool:
    """Return whether the selected provider/model can serve chat tool calls."""
    definition = PROVIDERS.get(str(provider).strip().lower())
    return bool(definition and definition.supports_tools and not _looks_like_non_chat_model(model))


def tool_capable_provider_names() -> list[str]:
    return [
        item.name for item in _configured_providers()
        if provider_supports_tools(item.name, _primary_model(item))
    ]


def tools_preflight() -> dict[str, Any]:
    order = [item.strip().lower() for item in (os.getenv("LLM_PROVIDER_ORDER") or DEFAULT_PROVIDER_ORDER).split(",") if item.strip()]
    diagnostics: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        provider = PROVIDERS.get(name)
        if provider is None:
            diagnostics.append({
                "provider": name,
                "status": "UNKNOWN_PROVIDER",
                "reason": "This provider name is not supported by the application.",
                "key_configured": False,
                "model_configured": False,
                "supports_tools": False,
            })
            continue

        key_configured = provider.local or bool(
            provider.key_env and os.getenv(provider.key_env, "").strip()
        )
        model = _primary_model(provider)
        model_configured = bool(model)
        if not key_configured and not model_configured:
            status = "MISSING_KEY_AND_MODEL"
            reason = "Add the provider credential and model identifier."
        elif not key_configured:
            status = "MISSING_KEY"
            reason = "Add the provider credential; its value is never shown here."
        elif not model_configured:
            status = "MISSING_MODEL"
            reason = f"Set {provider.model_env} to a chat model available to this account."
        elif _looks_like_non_chat_model(model):
            status = "NON_CHAT_MODEL"
            reason = "The configured model appears to be for audio, guard, embedding, or another non-chat task."
        elif not provider.supports_tools:
            status = "UNSUPPORTED_TOOL_CALLING"
            reason = "This provider is not enabled for tool calling by the current adapter."
        else:
            status = "READY"
            reason = "Configuration is eligible for tool calling; live credentials and model access are not verified."

        diagnostics.append({
            "provider": name,
            "model": model,
            "models": provider_models(provider),
            "status": status,
            "reason": reason,
            "key_configured": key_configured,
            "model_configured": model_configured,
            "supports_tools": provider.supports_tools,
        })

    configured = configured_provider_names()
    capable = tool_capable_provider_names()
    ok = bool(capable)
    if ok:
        overall_status = "READY"
        message = "At least one configured provider is eligible for tool calling; live access has not been tested."
    elif not configured:
        overall_status = "NO_PROVIDER_CONFIGURED"
        message = "No provider has both a usable credential and model configured."
    else:
        overall_status = "NO_TOOL_PROVIDER"
        message = "Configured providers are missing tool support or use a non-chat model."
    return {
        "ok": ok,
        "status": overall_status,
        "configured": configured,
        "tool_capable": capable,
        "providers": diagnostics,
        "message": message,
        "live_access_verified": False,
    }


def _free_openrouter_models(
    api_key: str,
    *,
    tools_requested: bool,
    timeout: int,
) -> list[str]:
    """Discover currently free OpenRouter models, without hard-coding a model id."""
    try:
        response = requests.get(
            OPENROUTER_MODELS_ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=min(timeout, 20),
        )
        response.raise_for_status()
        payload = response.json()
        models = payload.get("data") or []
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return []

    candidates: list[str] = []
    for item in models:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        pricing = item.get("pricing") or {}
        try:
            is_free = float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0
        except (TypeError, ValueError):
            is_free = False
        if not is_free:
            continue
        supported = item.get("supported_parameters") or []
        if tools_requested and "tools" not in set(supported):
            continue
        candidates.append(str(item["id"]))
    return candidates


def _openrouter_model_candidates(
    provider: Provider,
    *,
    tools_requested: bool,
    timeout: int,
) -> list[str]:
    configured = os.getenv(provider.model_env)
    if configured and configured.strip().lower() == "openrouter/free":
        # Delegate free-model selection to OpenRouter's router instead of
        # sequentially trying several free models in one tool conversation.
        return ["openrouter/free"]
    if not _is_auto_openrouter_model(configured):
        # A pinned value may be an ordered comma list (each costs one of the 50 daily free requests).
        return split_models(configured)
    api_key = os.getenv(provider.key_env or "", "")
    discovered = _free_openrouter_models(
        api_key,
        tools_requested=tools_requested,
        timeout=timeout,
    )
    max_models = max(1, int(os.getenv("OPENROUTER_MAX_FREE_MODELS", str(DEFAULT_MAX_FREE_MODELS))))
    if tools_requested and not discovered:
        raise RuntimeError(
            "RESOURCE_REQUEST: no OpenRouter model with verified tool support was found"
        )
    return discovered[:max_models] or ["openrouter/free"]



def configured_provider_names() -> list[str]:
    return [p.name for p in _configured_providers()]


def provider_requirement_names() -> list[str]:
    """Environment names read for each provider listed in LLM_PROVIDER_ORDER.

    Used by the dashboard to explain *why* a provider is not configured
    (for example a missing MODEL_GROQ or a misspelled key name).
    """
    order = os.getenv("LLM_PROVIDER_ORDER") or DEFAULT_PROVIDER_ORDER
    names: list[str] = []
    for raw_name in order.split(","):
        provider = PROVIDERS.get(raw_name.strip().lower())
        if provider is None:
            continue
        if provider.model_env not in names:
            names.append(provider.model_env)
        if provider.key_env and provider.key_env not in names:
            names.append(provider.key_env)
    return names



def _provider_endpoint(provider: Provider) -> str:
    base_url = os.getenv(provider.base_url_env) if provider.base_url_env else None
    if base_url:
        return f"{base_url.rstrip('/')}/chat/completions"
    return provider.endpoint



def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep OpenAI messages and provider metadata needed for same-provider replay."""
    allowed = {
        "role",
        "content",
        "name",
        "tool_calls",
        "tool_call_id",
        "extra_content",
        "thought_signature",
        "reasoning_details",
    }
    normalized: list[dict[str, Any]] = []
    for message in messages:
        item = {key: value for key, value in message.items() if key in allowed}
        content = item.get("content")
        if isinstance(content, str) and len(content) > 12000:
            item["content"] = content[:6000] + "\n[context trimmed]\n" + content[-6000:]
        normalized.append(item)

    configured_limit = max(1, int(os.getenv("LLM_MAX_INPUT_CHARS", str(MAX_SAFE_INPUT_CHARS))))
    max_chars = min(configured_limit, MAX_SAFE_INPUT_CHARS)
    text_indexes = [
        index for index, item in enumerate(normalized)
        if isinstance(item.get("content"), str)
    ]
    total = sum(len(normalized[index]["content"]) for index in text_indexes)
    if total > max_chars and text_indexes:
        def shorten(text: str, budget: int) -> str:
            marker = "\n[context trimmed]\n"
            if len(text) <= budget:
                return text
            if budget <= len(marker):
                return text[:budget]
            head = (budget - len(marker)) // 2
            tail = budget - len(marker) - head
            return text[:head] + marker + (text[-tail:] if tail else "")

        if len(text_indexes) == 1:
            index = text_indexes[0]
            normalized[index]["content"] = shorten(normalized[index]["content"], max_chars)
        else:
            first_index, last_index = text_indexes[0], text_indexes[-1]
            middle_indexes = text_indexes[1:-1]
            middle_reserve = min(max_chars // 10, sum(len(normalized[i]["content"]) for i in middle_indexes))
            edge_budget = max_chars - middle_reserve
            first_text = normalized[first_index]["content"]
            last_text = normalized[last_index]["content"]
            first_budget = min(len(first_text), edge_budget // 3)
            last_budget = min(len(last_text), edge_budget - first_budget)
            spare = edge_budget - first_budget - last_budget
            if spare:
                extra = min(len(first_text) - first_budget, spare)
                first_budget += extra
                spare -= extra
                last_budget += min(len(last_text) - last_budget, spare)
            normalized[first_index]["content"] = shorten(first_text, first_budget)
            normalized[last_index]["content"] = shorten(last_text, last_budget)
            middle_budget = max_chars - first_budget - last_budget
            middle_total = sum(len(normalized[i]["content"]) for i in middle_indexes)
            remaining = middle_budget
            for offset, index in enumerate(middle_indexes):
                text = normalized[index]["content"]
                budget = remaining if offset == len(middle_indexes) - 1 else min(
                    len(text), remaining,
                    middle_budget * len(text) // max(1, middle_total),
                )
                normalized[index]["content"] = shorten(text, budget)
                remaining = max(0, remaining - budget)
    return normalized



def _response_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
        detail = payload.get("error", payload)
        text = json.dumps(detail, ensure_ascii=False)
    except ValueError:
        text = response.text
    return text[:800].replace("\n", " ")


def _retry_delay(response: requests.Response, attempt: int) -> float | None:
    """Return a bounded delay only when a retry is likely to recover."""
    if _is_fixed_capacity_limit(response):
        return None
    if response.status_code not in RETRYABLE_STATUS:
        return None
    headers = getattr(response, "headers", {}) or {}
    raw_delay = headers.get("Retry-After")
    try:
        delay = float(raw_delay) if raw_delay is not None else None
    except (TypeError, ValueError):
        delay = None
    if delay is None:
        detail = _response_detail(response)
        match = re.search(r"(?:try again in|retry after)\s+(\d+(?:\.\d+)?)\s*s", detail, re.IGNORECASE)
        if match:
            delay = float(match.group(1))
        elif response.status_code == 429:
            # Avoid wasting retries on daily quotas and generic exhausted limits.
            return None
        else:
            delay = min(2 ** attempt, 8)
    return min(max(delay, 0.0), MAX_RETRY_DELAY_SECONDS)


class FallbackLLM(BaseLLM):
    def __init__(self, temperature: float = 0.0, timeout: int = 90):
        super().__init__(model="multi-provider-fallback", temperature=temperature)
        self.timeout = timeout
        self.providers = _configured_providers()
        self.last_provider: str | None = None
        self.last_model: str | None = None
        self.last_response_id: str | None = None
        self.last_errors: list[str] = []

    def call(
        self,
        messages: Union[str, List[Dict[str, Any]]],
        tools: Optional[List[dict]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Union[str, List[Dict[str, Any]]]:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        original_messages = _normalize_messages(messages)
        if not self.providers:
            raise RuntimeError(
                "RESOURCE_REQUEST: configure at least one LLM provider key and model "
                "(or start local FCC/Ollama and set its model)."
            )

        self.last_errors = []
        # Each provider receives only the original pre-tool conversation. A
        # provider-specific assistant/tool history never crosses this boundary.
        for provider in self.providers:
            configured_model = _primary_model(provider)
            if tools and not provider_supports_tools(provider.name, configured_model):
                self.last_errors.append(f"{provider.name}/{configured_model}:tool_calling_not_supported")
                continue
            try:
                models = (
                    _openrouter_model_candidates(
                        provider,
                        tools_requested=bool(tools),
                        timeout=self.timeout,
                    )
                    if provider.name == "openrouter"
                    else provider_models(provider)
                )
            except RuntimeError as exc:
                self.last_errors.append(f"{provider.name}/{configured_model}:{exc}")
                continue
            for model in models:
                if not model:
                    continue
                try:
                    return self._call_provider_session(
                        provider,
                        original_messages,
                        tools,
                        available_functions,
                        model=model,
                        tool_choice=kwargs.get("tool_choice"),
                    )
                except ProviderFailure as exc:
                    self.last_errors.append(f"{provider.name}/{model}:{exc}")
                    continue

        raise RuntimeError(
            "All configured LLM providers failed or exhausted their quotas. "
            + " | ".join(self.last_errors)
        )

    def _call_provider_session(
        self,
        provider: Provider,
        messages: list[dict[str, Any]],
        tools: Optional[List[dict]],
        available_functions: Optional[Dict[str, Any]],
        *,
        model: str,
        tool_choice: Any = None,
    ) -> Union[str, List[Dict[str, Any]]]:
        if provider.name == "gemini" and tools:
            raise ProviderFailure(
                "gemini: native tool calling disabled until thought_signature adapter is validated"
            )

        session_messages = list(messages)
        max_rounds = max(1, int(os.getenv("LLM_MAX_TOOL_ROUNDS", str(DEFAULT_MAX_TOOL_ROUNDS))))
        for round_number in range(max_rounds):
            api_key = os.getenv(provider.key_env, "local") if provider.key_env else "local"
            configured_output_tokens = max(
                1,
                int(os.getenv("LLM_MAX_OUTPUT_TOKENS", str(MAX_SAFE_OUTPUT_TOKENS))),
            )
            provider_output_limit = (
                MAX_GROQ_OUTPUT_TOKENS
                if provider.name == "groq"
                else MAX_SAFE_OUTPUT_TOKENS
            )
            payload: dict[str, Any] = {
                "model": model,
                "messages": _normalize_messages(session_messages),
                "temperature": self.temperature,
                "max_tokens": min(configured_output_tokens, provider_output_limit),
            }
            if provider.name == "groq" and "gpt-oss" in (model or "").lower():
                # gpt-oss spends max_tokens on hidden reasoning first; at the ~900-token Groq
                # cap that leaves a truncated JSON reply. Low effort keeps room for the answer.
                payload["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")
            if tools:
                payload["tools"] = tools
                if tool_choice is not None and round_number == 0:
                    payload["tool_choice"] = tool_choice
            for attempt in range(MAX_PROVIDER_RETRIES + 1):
                budget = load_current_usage_budget()
                reservation = None
                if budget is not None:
                    try:
                        reservation = budget.before_request(provider.name, model, payload)
                    except BudgetExceeded as exc:
                        raise ProviderFailure(f"{provider.name}:daily_budget_exhausted:{exc}") from exc
                try:
                    response = requests.post(
                        _provider_endpoint(provider),
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                        timeout=self.timeout,
                    )
                except requests.RequestException as exc:
                    if budget is not None and reservation is not None:
                        budget.record_network_error(reservation)
                    raise ProviderFailure(f"{provider.name}:RequestException:{exc}") from exc
                if budget is not None and reservation is not None:
                    # Settlement failure is fatal; never repeat a provider call because
                    # local accounting failed after the request was already sent.
                    budget.record_response(reservation, response)
                delay = _retry_delay(response, attempt) if attempt < MAX_PROVIDER_RETRIES else None
                if delay is None:
                    break
                time.sleep(delay)

            if response.status_code >= 400:
                category = (
                    "non_retryable_fixed_capacity"
                    if _is_fixed_capacity_limit(response)
                    else "retryable" if response.status_code in RETRYABLE_STATUS
                    else "non_retryable"
                )
                raise ProviderFailure(
                    f"{provider.name}:{response.status_code}:{category}:{_response_detail(response)}"
                )

            try:
                body = response.json()
                choices = body.get("choices") or []
                message = choices[0]["message"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ProviderFailure(f"{provider.name}:invalid_response:{type(exc).__name__}:{exc}") from exc

            self.last_provider = provider.name
            self.last_model = body.get("model") or model
            self.last_response_id = body.get("id")
            tool_calls = message.get("tool_calls") or []
            if tool_calls and available_functions:
                session_messages.append(message)
                for tool_call in tool_calls:
                    try:
                        function = tool_call["function"]
                        name = function["name"]
                        if name not in available_functions:
                            raise ValueError(f"unknown tool {name}")
                        args = json.loads(function.get("arguments") or "{}")
                        result = available_functions[name](**args)
                        session_messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "name": name,
                            "content": str(result),
                        })
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        raise ProviderFailure(f"{provider.name}:invalid_tool_call:{exc}") from exc
                continue
            if tool_calls:
                return tool_calls

            content = message.get("content")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            if not isinstance(content, str) or not content.strip():
                raise ProviderFailure(
                    f"{provider.name}:EMPTY_PROVIDER_RESPONSE:model={self.last_model}:"
                    f"finish_reason={(choices[0] or {}).get('finish_reason')}"
                )
            return content

        raise ProviderFailure(f"{provider.name}:TOOL_ROUND_LIMIT_EXCEEDED:{max_rounds}")

    def supports_function_calling(self) -> bool:
        return any(
            provider_supports_tools(item.name, _primary_model(item))
            for item in self.providers
        )

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return int(os.getenv("LLM_CONTEXT_WINDOW", "32768"))


def build_llm() -> FallbackLLM:
    return FallbackLLM(
        temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "90")),
    )
