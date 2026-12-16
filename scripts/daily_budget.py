#!/usr/bin/env python3
"""Reserve and reconcile a daily LLM budget across GitHub Actions runs.

Usage:
  python scripts/daily_budget.py reserve
  python scripts/daily_budget.py finalize

The workflow serializes runs and stores one immutable reservation artifact per
run plus a final artifact when the run finishes. If a run is interrupted, its
reservation remains charged for that UTC day.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = "daily_llm_budget_v1"
LEDGER_PATH = Path("artifacts/usage/ledger.json")
ARTIFACT_PREFIXES = ("llm-budget-reservation-", "llm-budget-final-")
OPENROUTER_KEY_ENDPOINT = "https://openrouter.ai/api/v1/key"


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a non-negative integer") from exc
    if value < 0:
        raise RuntimeError(f"{name} must be a non-negative integer")
    return value


def _model_env(provider: str) -> str:
    return {
        "gemini": "MODEL_GEMINI", "groq": "MODEL_GROQ", "openrouter": "MODEL_OPENROUTER",
        "cerebras": "MODEL_CEREBRAS", "fcc": "MODEL_FCC", "ollama": "MODEL_OLLAMA",
    }.get(provider, f"MODEL_{provider.upper()}")


def _key_env(provider: str) -> str:
    return {
        "gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY",
        "cerebras": "CEREBRAS_API_KEY", "fcc": "FCC_API_KEY", "ollama": "OLLAMA_API_KEY",
    }.get(provider, f"{provider.upper()}_API_KEY")


def configured_providers() -> list[str]:
    order = os.getenv("LLM_PROVIDER_ORDER", "groq,openrouter")
    selected: list[str] = []
    for raw in order.split(","):
        provider = raw.strip().lower()
        if not provider or provider in selected:
            continue
        model = os.getenv(_model_env(provider), "").strip()
        if provider == "openrouter" and not model:
            model = "auto"
        has_credentials = provider in {"fcc", "ollama"} or bool(os.getenv(_key_env(provider), "").strip())
        if model and has_credentials:
            selected.append(provider)
    return selected


def provider_caps(provider: str) -> dict[str, dict[str, int]]:
    """Return daily account caps and the maximum amount reserved per run.

    Zero means that the corresponding unit is not enforced by this provider
    budget. New external providers must set all four LLM_DAILY_* variables.
    """
    if provider == "groq":
        model = os.getenv(_model_env(provider), "").strip().lower()
        # Groq's published free-tier values for these chat models are 200K TPD
        # and 100 RPD. Keep a 20% buffer for requests outside this workflow.
        if model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"}:
            defaults = (160_000, 80, 40_000, 25)
        else:
            defaults = None
    elif provider == "openrouter":
        defaults = (0, 40, 40_000, 20)
    elif provider in {"fcc", "ollama"}:
        defaults = (0, 0, 0, 0)
    else:
        defaults = None
    prefix = f"LLM_DAILY_{provider.upper()}"
    env_names = (
        f"{prefix}_TOKEN_CAP", f"{prefix}_REQUEST_CAP",
        f"{prefix}_RUN_TOKEN_RESERVE", f"{prefix}_RUN_REQUEST_RESERVE",
    )
    if defaults is None:
        if any(os.getenv(name) is None for name in env_names):
            raise RuntimeError(
                f"Provider {provider} has no budget policy; set {', '.join(env_names)}."
            )
        defaults = (0, 0, 0, 0)
    daily_tokens, daily_requests, run_tokens, run_requests = (
        _env_int(name, default) for name, default in zip(env_names, defaults)
    )
    return {
        "daily": {"tokens": daily_tokens, "requests": daily_requests},
        "run": {"tokens": run_tokens, "requests": run_requests},
    }


def aggregate_ledgers(ledgers: Iterable[dict[str, Any]], utc_date: str) -> dict[str, dict[str, int]]:
    """Sum one record per run, preferring a final record over its reservation."""
    selected: dict[str, dict[str, Any]] = {}
    for ledger in ledgers:
        if ledger.get("schema_version") != SCHEMA_VERSION or ledger.get("utc_date") != utc_date:
            continue
        run_id = str(ledger.get("run_id", ""))
        if not run_id:
            continue
        old = selected.get(run_id)
        if old is None or (old.get("state") != "final" and ledger.get("state") == "final"):
            selected[run_id] = ledger
    totals: dict[str, dict[str, int]] = {}
    request_snapshots: dict[str, int] = {}
    for ledger in selected.values():
        providers = ledger.get("providers") or {}
        baselines = ledger.get("bootstrap_baseline") or {}
        for provider in set(providers) | set(baselines):
            data = providers.get(provider, {})
            if ledger.get("state") == "reserved":
                requests = int((data.get("reserved") or {}).get("requests", 0))
                tokens = int((data.get("reserved") or {}).get("tokens", 0))
            else:
                usage = data.get("usage") or {}
                requests = int(usage.get("requests", 0))
                tokens = (
                    int(usage.get("input_tokens", 0))
                    + int(usage.get("output_tokens", 0))
                    + int(usage.get("unsettled_reserved_tokens", 0))
                )
            baseline = baselines.get(provider) or {}
            requests += int(baseline.get("requests", 0))
            tokens += int(baseline.get("tokens", 0))
            totals.setdefault(provider, {"requests": 0, "tokens": 0})
            totals[provider]["requests"] += requests
            totals[provider]["tokens"] += tokens
            headers = data.get("last_rate_limit_headers") or {}
            try:
                limit = int(headers["x-ratelimit-limit-requests"])
                remaining = int(headers["x-ratelimit-remaining-requests"])
                request_snapshots[provider] = max(
                    request_snapshots.get(provider, 0), max(0, limit - remaining)
                )
            except (KeyError, TypeError, ValueError):
                pass
    for provider, snapshot in request_snapshots.items():
        totals.setdefault(provider, {"requests": 0, "tokens": 0})
        totals[provider]["requests"] = max(totals[provider]["requests"], snapshot)
    return totals


def _api_headers() -> dict[str, str]:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required to read the shared Actions budget ledger.")
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}


def _api_url(path: str) -> str:
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if not repo or "/" not in repo:
        raise RuntimeError("GITHUB_REPOSITORY is missing or invalid.")
    base = os.getenv("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    return f"{base}/repos/{repo}{path}"


def list_budget_artifacts() -> list[dict[str, Any]]:
    """List all retained budget artifacts; fail closed if history is unreadable."""
    artifacts: list[dict[str, Any]] = []
    page = 1
    while True:
        response = requests.get(
            _api_url("/actions/artifacts"), headers=_api_headers(),
            params={"per_page": 100, "page": page}, timeout=30,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Could not read Actions artifact history (HTTP {response.status_code}).")
        payload = response.json()
        page_items = payload.get("artifacts") or []
        artifacts.extend(
            item for item in page_items
            if not item.get("expired") and str(item.get("name", "")).startswith(ARTIFACT_PREFIXES)
        )
        if len(page_items) < 100:
            break
        page += 1
    return artifacts


def download_budget_ledger(artifact: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(
        artifact["archive_download_url"], headers=_api_headers(), timeout=30
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Could not download budget artifact {artifact.get('name')} (HTTP {response.status_code}).")
    try:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            candidates = [name for name in archive.namelist() if name.endswith("ledger.json")]
            if len(candidates) != 1:
                raise RuntimeError(f"Budget artifact {artifact.get('name')} has no unique ledger.json.")
            return json.loads(archive.read(candidates[0]).decode("utf-8"))
    except (zipfile.BadZipFile, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Budget artifact {artifact.get('name')} is unreadable.") from exc


def historical_totals(utc_date: str, current_run_id: str) -> tuple[dict[str, dict[str, int]], bool]:
    artifacts = list_budget_artifacts()
    by_run: dict[str, list[dict[str, Any]]] = {}
    for artifact in artifacts:
        name = str(artifact.get("name", ""))
        run_id = re.sub(r"^llm-budget-(?:reservation|final)-", "", name)
        if run_id and run_id != current_run_id:
            by_run.setdefault(run_id, []).append(artifact)
    ledgers = []
    for run_id, candidates in by_run.items():
        finals = [item for item in candidates if str(item.get("name", "")).startswith("llm-budget-final-")]
        selected = finals or [item for item in candidates if str(item.get("name", "")).startswith("llm-budget-reservation-")]
        for artifact in selected[:1]:
            ledger = download_budget_ledger(artifact)
            if str(ledger.get("run_id")) != run_id:
                raise RuntimeError(f"Budget artifact run ID mismatch for {run_id}.")
            ledgers.append(ledger)
    return aggregate_ledgers(ledgers, utc_date), bool(artifacts)


def openrouter_free_usage() -> tuple[int, int] | None:
    """Read the current OpenRouter key's free-model request counter without inference."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return None
    response = requests.get(
        OPENROUTER_KEY_ENDPOINT,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=20,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Could not read OpenRouter key quota (HTTP {response.status_code}).")
    info = (response.json().get("data") or {}).get("free_model_daily_requests")
    if not isinstance(info, dict):
        raise RuntimeError("OpenRouter did not return free_model_daily_requests; refusing an unmetered free-model run.")
    try:
        used, limit = int(info.get("used", 0)), int(info.get("limit", 0))
        if limit <= 0:
            raise RuntimeError("OpenRouter returned a zero or invalid free-model request limit.")
        return used, limit
    except (TypeError, ValueError) as exc:
        raise RuntimeError("OpenRouter returned an invalid free-model request counter.") from exc


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)
    except OSError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _write_github_env(name: str, value: str) -> None:
    github_env = os.getenv("GITHUB_ENV")
    if github_env:
        with open(github_env, "a", encoding="utf-8") as handle:
            handle.write(f"{name}={value}\n")
    else:
        os.environ[name] = value


def _write_github_output(name: str, value: str) -> None:
    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            handle.write(f"{name}={value}\n")


def _manual_budget_override_requested() -> bool:
    """Allow only an explicit workflow_dispatch choice to bypass local daily caps."""
    return (
        os.getenv("GITHUB_EVENT_NAME", "").strip() == "workflow_dispatch"
        and os.getenv("LLM_DAILY_BUDGET_OVERRIDE", "").strip().lower() == "true"
    )


def reserve() -> dict[str, Any]:
    run_id = f"{os.getenv('GITHUB_RUN_ID', 'local-run')}-{os.getenv('GITHUB_RUN_ATTEMPT', '1')}"
    utc_date = datetime.now(timezone.utc).date().isoformat()
    budget_override = _manual_budget_override_requested()
    configured = configured_providers()
    if not configured:
        raise RuntimeError("No configured LLM provider is available for budget reservation.")
    totals, has_budget_history = historical_totals(utc_date, run_id)
    bootstrap_baseline: dict[str, dict[str, int]] = {}
    if not has_budget_history and "groq" in configured:
        token_raw = os.getenv("LLM_DAILY_GROQ_BOOTSTRAP_TOKENS", "").strip()
        request_raw = os.getenv("LLM_DAILY_GROQ_BOOTSTRAP_REQUESTS", "").strip()
        if not token_raw or not request_raw:
            raise RuntimeError(
                "No budget artifacts exist yet. Set LLM_DAILY_GROQ_BOOTSTRAP_TOKENS and "
                "LLM_DAILY_GROQ_BOOTSTRAP_REQUESTS to the already-used UTC-day amounts "
                "before the first workflow run."
            )
        bootstrap_baseline["groq"] = {
            "tokens": _env_int("LLM_DAILY_GROQ_BOOTSTRAP_TOKENS", 0),
            "requests": _env_int("LLM_DAILY_GROQ_BOOTSTRAP_REQUESTS", 0),
        }
        totals["groq"] = dict(bootstrap_baseline["groq"])

    openrouter_live = None
    openrouter_model = os.getenv("MODEL_OPENROUTER", "auto").strip().lower()
    openrouter_is_free = openrouter_model in {"", "auto", "free", "openrouter/free"} or openrouter_model.endswith(":free")
    openrouter_quota_error = None
    if "openrouter" in configured and openrouter_is_free:
        try:
            openrouter_live = openrouter_free_usage()
        except (RuntimeError, requests.RequestException) as exc:
            openrouter_quota_error = str(exc)

    active: list[str] = []
    providers: dict[str, Any] = {}
    run_limits: dict[str, Any] = {}
    excluded: list[str] = []
    over_budget_providers: list[str] = []
    for provider in configured:
        if provider == "openrouter" and openrouter_is_free and openrouter_quota_error:
            excluded.append(f"openrouter: live quota unavailable; provider disabled ({openrouter_quota_error})")
            continue
        try:
            caps = provider_caps(provider)
        except RuntimeError as exc:
            excluded.append(f"{provider}: provider budget policy is missing ({exc})")
            continue
        previous = totals.get(provider, {"requests": 0, "tokens": 0})
        used_requests = int(previous.get("requests", 0))
        used_tokens = int(previous.get("tokens", 0))
        daily_requests = caps["daily"]["requests"]
        daily_tokens = caps["daily"]["tokens"]
        if provider == "openrouter" and openrouter_live:
            live_used, live_limit = openrouter_live
            used_requests = max(used_requests, live_used)
            # A manual override may bypass this repository's conservative cap,
            # never the provider's live free-request quota.
            if live_limit and used_requests + caps["run"]["requests"] > live_limit:
                excluded.append(
                    "openrouter: live provider request quota is insufficient; override cannot bypass it"
                )
                continue
        run_reserve = caps["run"]
        local_overages = []
        if daily_requests and used_requests + run_reserve["requests"] > daily_requests:
            local_overages.append("requests")
        if daily_tokens and used_tokens + run_reserve["tokens"] > daily_tokens:
            local_overages.append("tokens")
        if local_overages and not budget_override:
            excluded.append(
                f"{provider}: daily {'/'.join(local_overages)} reserve would exceed local cap"
            )
            continue
        if local_overages:
            over_budget_providers.append(provider)
        active.append(provider)
        run_limits[provider] = dict(run_reserve)
        providers[provider] = {
            "model_configured": os.getenv(_model_env(provider), "auto" if provider == "openrouter" else ""),
            "limits": caps,
            "reserved": dict(run_reserve),
            "usage": {
                "requests": 0, "input_tokens": 0, "output_tokens": 0,
                "estimated_calls": 0, "models": {},
            },
            "pending_tokens": 0,
        }
    if not active:
        raise RuntimeError(
            "Daily LLM budget exhausted; no provider has enough remaining quota. "
            + " | ".join(excluded)
            + " Manual workflow_dispatch offers `continue_over_local_cap` to bypass local daily caps only; "
            "per-run reserves and OpenRouter live quota remain enforced."
        )

    ledger = {
        "schema_version": SCHEMA_VERSION,
        "state": "reserved",
        "run_id": run_id,
        "utc_date": utc_date,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider_order": active,
        "providers": providers,
        "bootstrap_baseline": bootstrap_baseline,
        "run_limits": run_limits,
        "excluded_providers": excluded,
        "budget_override": {
            "requested": budget_override,
            "scope": "local_daily_caps_only",
            "over_budget_providers": over_budget_providers,
            "per_run_reserves_enforced": True,
            "openrouter_live_quota_enforced": True,
        },
    }
    _write_json(LEDGER_PATH, ledger)
    _write_github_env("LLM_PROVIDER_ORDER", ",".join(active))
    _write_github_env("LLM_DAILY_BUDGET_FILE", LEDGER_PATH.as_posix())
    _write_github_env("LLM_DAILY_BUDGET_REQUIRED", "true")
    _write_github_output("reserved", "true")
    if budget_override:
        print(
            "DAILY_BUDGET_OVERRIDE: manual continue selected; local daily caps bypassed for "
            f"{over_budget_providers or 'no provider'}, while per-run reserves and OpenRouter live quota remain enforced."
        )
    print(json.dumps({
        "status": "RESERVED", "utc_date": utc_date, "provider_order": active,
        "excluded_providers": excluded,
        "budget_override": ledger["budget_override"],
        "reservations": {name: item["reserved"] for name, item in providers.items()},
    }, ensure_ascii=False, indent=2))
    return ledger


def finalize() -> dict[str, Any]:
    if not LEDGER_PATH.exists():
        raise RuntimeError("Reservation ledger is missing; cannot finalize usage.")
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    if ledger.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("Unsupported daily LLM budget ledger schema.")
    current_run_id = f"{os.getenv('GITHUB_RUN_ID', 'local-run')}-{os.getenv('GITHUB_RUN_ATTEMPT', '1')}"
    if str(ledger.get("run_id")) != current_run_id:
        raise RuntimeError("Current budget ledger belongs to a different workflow run.")
    for entry in ledger.get("providers", {}).values():
        usage = entry.setdefault("usage", {})
        pending = int(entry.get("pending_tokens", 0))
        if pending:
            usage["unsettled_reserved_tokens"] = int(usage.get("unsettled_reserved_tokens", 0)) + pending
        for model_usage in usage.get("models", {}).values():
            model_pending = int(model_usage.get("pending_tokens", 0))
            if model_pending:
                model_usage["unsettled_reserved_tokens"] = (
                    int(model_usage.get("unsettled_reserved_tokens", 0)) + model_pending
                )
            model_usage["pending_tokens"] = 0
        entry["pending_tokens"] = 0
    ledger["state"] = "final"
    ledger["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(LEDGER_PATH, ledger)
    summary = {
        provider: {
            "requests": entry["usage"]["requests"],
            "input_tokens": entry["usage"]["input_tokens"],
            "output_tokens": entry["usage"]["output_tokens"],
            "estimated_calls": entry["usage"]["estimated_calls"],
            "unsettled_reserved_tokens": entry["usage"].get("unsettled_reserved_tokens", 0),
            "models": entry["usage"].get("models", {}),
        }
        for provider, entry in ledger.get("providers", {}).items()
    }
    print(json.dumps({"status": "FINAL", "usage": summary}, ensure_ascii=False, indent=2))
    return ledger


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"reserve", "finalize"}:
        print("Usage: python scripts/daily_budget.py {reserve|finalize}", file=sys.stderr)
        return 2
    try:
        reserve() if sys.argv[1] == "reserve" else finalize()
        return 0
    except (OSError, RuntimeError, requests.RequestException, ValueError, KeyError) as exc:
        print(f"DAILY_BUDGET_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
