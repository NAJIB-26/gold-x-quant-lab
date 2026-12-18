"""Runtime configuration shared by CLI, Streamlit, and research tools."""
from __future__ import annotations

import os
from typing import Any


SECRET_NAMES = (
    "FRED_API_KEY",
    "TWELVE_DATA_API_KEY",
    "LLM_PROVIDER_ORDER",
    "LLM_TIMEOUT_SECONDS",
    "LLM_TEMPERATURE",
    "LLM_CONTEXT_WINDOW",
    "LLM_MAX_INPUT_CHARS",
    "LLM_MAX_OUTPUT_TOKENS",
    "LLM_MAX_TOOL_ROUNDS",
    "OPENROUTER_MAX_FREE_MODELS",
    "LLM_SMOKE_TEST_FILE",
    "GEMINI_API_KEY",
    "MODEL_GEMINI",
    "GROQ_API_KEY",
    "MODEL_GROQ",
    "OPENROUTER_API_KEY",
    "MODEL_OPENROUTER",
    "CEREBRAS_API_KEY",
    "MODEL_CEREBRAS",
    "FCC_BASE_URL",
    "FCC_API_KEY",
    "MODEL_FCC",
    "OLLAMA_BASE_URL",
    "OLLAMA_API_KEY",
    "MODEL_OLLAMA",
    "AUDIT_STORE_GITHUB_TOKEN",
    "AUDIT_STORE_GITHUB_REPO",
    "AUDIT_STORE_GITHUB_BRANCH",
    "AUDIT_STORE_GITHUB_ROOT",
    "AUDIT_STORE_GITHUB_API",
    "ARCHIVE_STORE_GITHUB_TOKEN",
    "ARCHIVE_STORE_GITHUB_READ_TOKEN",
    "ARCHIVE_STORE_GITHUB_REPO",
    "ARCHIVE_STORE_GITHUB_BRANCH",
    "ARCHIVE_STORE_MARKET_DATA_ROOT",
    "ARCHIVE_STORE_GITHUB_API",
)


def _streamlit_secrets() -> Any:
    try:
        import streamlit as st  # type: ignore[reportMissingImports]

        return st.secrets
    except Exception:
        return None


# Secret names that are easy to mistype in App settings → Secrets. A typo here
# silently disables a provider (the app reports "No LLM provider ... configured").
KNOWN_SECRET_TYPOS = {
    "GROK_API_KEY": "GROQ_API_KEY",
    "GROK_KEY": "GROQ_API_KEY",
    "GROQ_KEY": "GROQ_API_KEY",
    "MODEL_GROK": "MODEL_GROQ",
    "GROQ_MODEL": "MODEL_GROQ",
    "OPENROUTER_KEY": "OPENROUTER_API_KEY",
    "OPEN_ROUTER_API_KEY": "OPENROUTER_API_KEY",
    "MODEL_OPEN_ROUTER": "MODEL_OPENROUTER",
    "OPENROUTER_MODEL": "MODEL_OPENROUTER",
    "FRED_KEY": "FRED_API_KEY",
    "FRED_API": "FRED_API_KEY",
    "TWELVEDATA_API_KEY": "TWELVE_DATA_API_KEY",
    "TWELVE_DATA_KEY": "TWELVE_DATA_API_KEY",
    "GEMINI_KEY": "GEMINI_API_KEY",
    "GEMINI_MODEL": "MODEL_GEMINI",
    "CEREBRAS_KEY": "CEREBRAS_API_KEY",
}


def secret_typo_hints(secret_names) -> list[dict[str, str]]:
    """Return mistyped secret names that shadow a name the app actually reads."""
    names = {str(name).strip() for name in secret_names}
    hints: list[dict[str, str]] = []
    for name in sorted(names):
        expected = KNOWN_SECRET_TYPOS.get(name.upper())
        if expected and expected not in names:
            hints.append({"found": name, "expected": expected})
    return hints


def load_runtime_secrets() -> None:
    """Copy configured Streamlit secrets into env without overwriting env values."""
    secrets = _streamlit_secrets()
    if secrets is None:
        return
    for name in SECRET_NAMES:
        if os.getenv(name):
            continue
        try:
            value = secrets.get(name)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            os.environ[name] = str(value).strip()


def missing_resources() -> tuple[list[str], list[str]]:
    """Return missing data keys and configured LLM provider names."""
    load_runtime_secrets()
    missing_data = [
        name for name in ("FRED_API_KEY", "TWELVE_DATA_API_KEY") if not os.getenv(name)
    ]
    from llm_router import configured_provider_names

    return missing_data, configured_provider_names()


def llm_configuration_snapshot() -> dict[str, Any]:
    """Return non-secret diagnostics for hosted dashboards and support checks."""
    load_runtime_secrets()
    from llm_router import PROVIDERS

    order = [item.strip().lower() for item in os.getenv("LLM_PROVIDER_ORDER", "openrouter").split(",") if item.strip()]
    entries: list[dict[str, Any]] = []
    for name in order:
        provider = PROVIDERS.get(name)
        if provider is None:
            entries.append({"provider": name, "status": "UNKNOWN_PROVIDER"})
            continue
        key_configured = provider.local or bool(provider.key_env and os.getenv(provider.key_env, "").strip())
        model = os.getenv(provider.model_env, "").strip() or provider.default_model
        entries.append({
            "provider": name,
            "key_configured": key_configured,
            "model_configured": bool(model),
            "model": model or None,
            "supports_tools": provider.supports_tools,
            "ready": key_configured and bool(model),
        })
    return {
        "provider_order": order,
        "providers": entries,
        "configured_provider_names": [item["provider"] for item in entries if item.get("ready")],
        "secret_values_exposed": False,
    }
