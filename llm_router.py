"""Failover LLM for CrewAI using OpenAI-compatible providers.

Provider order is configured with LLM_PROVIDER_ORDER. The router advances only on
quota/rate-limit/transient failures and never fabricates a response.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import requests
from crewai import BaseLLM

DEFAULT_OPENROUTER_MODEL = "openrouter/free"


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
    "gemini": Provider(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "GEMINI_API_KEY",
        "MODEL_GEMINI",
        supports_tools=True,
    ),
    "groq": Provider("groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "MODEL_GROQ"),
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

RETRYABLE_STATUS = {402, 408, 409, 425, 429, 500, 502, 503, 504}


def _configured_providers() -> list[Provider]:
    order = os.getenv("LLM_PROVIDER_ORDER", "openrouter")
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


def configured_provider_names() -> list[str]:
    return [p.name for p in _configured_providers()]


def _provider_endpoint(provider: Provider) -> str:
    base_url = os.getenv(provider.base_url_env) if provider.base_url_env else None
    if base_url:
        return f"{base_url.rstrip('/')}/chat/completions"
    return provider.endpoint


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only OpenAI-compatible message fields before provider submission."""
    # Gemini 3+ returns the opaque thought signature inside provider-specific
    # metadata (usually tool_calls[].extra_content.google). Keep that metadata
    # when replaying the assistant tool-call message; dropping it causes a 400
    # INVALID_ARGUMENT on the next Gemini turn.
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

    max_chars = int(os.getenv("LLM_MAX_INPUT_CHARS", "24000"))
    total = sum(len(str(item.get("content", ""))) for item in normalized)
    if total > max_chars:
        for item in normalized[1:-1]:
            content = item.get("content")
            if isinstance(content, str) and len(content) > 2000:
                item["content"] = content[:1000] + "\n[context trimmed]\n" + content[-1000:]
        total = sum(len(str(item.get("content", ""))) for item in normalized)
        if total > max_chars and normalized:
            last = normalized[-1].get("content", "")
            if isinstance(last, str):
                normalized[-1]["content"] = last[:max_chars]
    return normalized


class FallbackLLM(BaseLLM):
    def __init__(self, temperature: float = 0.0, timeout: int = 90):
        super().__init__(model="multi-provider-fallback", temperature=temperature)
        self.timeout = timeout
        self.providers = _configured_providers()
        self.last_provider: str | None = None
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
        messages = _normalize_messages(messages)
        if not self.providers:
            raise RuntimeError(
                "RESOURCE_REQUEST: configure at least one LLM provider key and model "
                "(or start local FCC/Ollama and set its model)."
            )

        self.last_errors = []
        for provider in self.providers:
            model = os.getenv(provider.model_env) or provider.default_model
            api_key = os.getenv(provider.key_env, "local") if provider.key_env else "local"
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024")),
            }
            if tools:
                payload["tools"] = tools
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
                if response.status_code in RETRYABLE_STATUS:
                    self.last_errors.append(f"{provider.name}:{response.status_code}")
                    continue
                if response.status_code >= 400:
                    detail = response.text[:500].replace("\n", " ")
                    self.last_errors.append(f"{provider.name}:{response.status_code}:{detail}")
                    continue
                body = response.json()
                message = body["choices"][0]["message"]
                if message.get("tool_calls") and available_functions:
                    return self._handle_function_calls(
                        messages, tools, available_functions, message, provider
                    )
                if message.get("tool_calls"):
                    self.last_provider = provider.name
                    return message["tool_calls"]
                content = message.get("content")
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") for part in content if isinstance(part, dict)
                    )
                if not content:
                    raise ValueError("provider returned empty content")
                self.last_provider = provider.name
                return content
            except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                self.last_errors.append(f"{provider.name}:{type(exc).__name__}:{exc}")
                continue

        raise RuntimeError(
            "All configured LLM providers failed or exhausted their quotas. "
            + " | ".join(self.last_errors)
        )

    def _handle_function_calls(self, messages, tools, available_functions, message, provider):
        messages = list(messages)
        messages.append(message)
        for tool_call in message.get("tool_calls", []):
            name = tool_call["function"]["name"]
            if name not in available_functions:
                raise RuntimeError(f"Unknown tool requested by {provider.name}: {name}")
            import json
            args = json.loads(tool_call["function"].get("arguments", "{}"))
            result = available_functions[name](**args)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "name": name,
                "content": str(result),
            })
        return self.call(messages, tools, None, available_functions)

    def supports_function_calling(self) -> bool:
        # Gemini AI Studio and OpenRouter expose the OpenAI-compatible native
        # tool-call protocol. CrewAI's text-tool fallback lets models claim that
        # data tools were used even when no tool call occurred, so use native
        # calls whenever the first configured provider advertises tool support.
        return bool(self.providers) and self.providers[0].supports_tools

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return int(os.getenv("LLM_CONTEXT_WINDOW", "32768"))


def build_llm() -> FallbackLLM:
    return FallbackLLM(
        temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "90")),
    )
