"""Durable storage for run artifacts and verified historical market data.

Run artifacts retain their existing Contents API layout. Market series use a
separate ``verified-market-data/`` root and an atomic Git commit containing the
CSV plus its manifest. Only newly observed daily rows are validated and added;
existing rows are integrity-checked by the manifest SHA-256 and are not
revalidated semantically.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

import requests


DEFAULT_GITHUB_API = "https://api.github.com"
DEFAULT_AUDIT_BRANCH = "main"
DEFAULT_AUDIT_ROOT = "streamlit-runs"
DEFAULT_MARKET_DATA_ROOT = "verified-market-data"
MARKET_MANIFEST_VERSION = 1


class AuditStoreError(RuntimeError):
    """A durable GitHub store could not accept or verify an artifact."""


class MarketArchiveConflict(AuditStoreError):
    """The target branch changed while a market archive was being updated."""


def _env_first(*names: str) -> str:
    """Return the first non-empty stripped environment variable from *names*."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _repo_env(*, archive: bool = False) -> str:
    if archive:
        return _env_first("ARCHIVE_STORE_GITHUB_REPO", "AUDIT_STORE_GITHUB_REPO")
    return _env_first("AUDIT_STORE_GITHUB_REPO", "ARCHIVE_STORE_GITHUB_REPO")


def _branch_env(*, archive: bool = False) -> str:
    if archive:
        return _env_first("ARCHIVE_STORE_GITHUB_BRANCH", "AUDIT_STORE_GITHUB_BRANCH") or DEFAULT_AUDIT_BRANCH
    return _env_first("AUDIT_STORE_GITHUB_BRANCH", "ARCHIVE_STORE_GITHUB_BRANCH") or DEFAULT_AUDIT_BRANCH


def _read_token_env(*, archive: bool = False) -> str:
    if archive:
        return _env_first(
            "ARCHIVE_STORE_GITHUB_READ_TOKEN",
            "AUDIT_STORE_GITHUB_READ_TOKEN",
            "ARCHIVE_STORE_GITHUB_TOKEN",
            "AUDIT_STORE_GITHUB_TOKEN",
        )
    return _env_first(
        "AUDIT_STORE_GITHUB_READ_TOKEN",
        "ARCHIVE_STORE_GITHUB_READ_TOKEN",
        "AUDIT_STORE_GITHUB_TOKEN",
        "ARCHIVE_STORE_GITHUB_TOKEN",
    )


def _write_token_env(*, archive: bool = False) -> str:
    if archive:
        return _env_first("ARCHIVE_STORE_GITHUB_TOKEN", "AUDIT_STORE_GITHUB_TOKEN")
    return _env_first("AUDIT_STORE_GITHUB_TOKEN", "ARCHIVE_STORE_GITHUB_TOKEN")


def _configured() -> bool:
    """Whether the run-artifact/writer credential is configured."""
    return bool(_write_token_env(archive=False) and _repo_env(archive=False))


def _archive_write_configured() -> bool:
    return bool(_write_token_env(archive=True) and _repo_env(archive=True))


def _archive_read_configured() -> bool:
    return bool(_read_token_env(archive=True) and _repo_env(archive=True))


def audit_store_status() -> dict[str, Any]:
    """Return non-secret configuration diagnostics for the dashboard."""
    repo = _repo_env(archive=False)
    return {
        "backend": "github_contents" if _configured() else "local_only",
        "configured": _configured(),
        "repository": repo or None,
        "repository_configured": bool(repo),
        "token_configured": bool(_write_token_env(archive=False)),
        "branch": _branch_env(archive=False),
        "root": _env_first("AUDIT_STORE_GITHUB_ROOT") or DEFAULT_AUDIT_ROOT,
        "market_data_root": _market_root(),
        "secret_values_exposed": False,
    }


def market_archive_status() -> dict[str, Any]:
    """Expose archive configuration without reading or revealing credentials."""
    repo = _repo_env(archive=True)
    return {
        "backend": "github_git_data" if _archive_read_configured() else "unconfigured",
        "configured": _archive_read_configured(),
        "write_configured": _archive_write_configured(),
        "repository": repo or None,
        "repository_configured": bool(repo),
        "token_configured": bool(_read_token_env(archive=True)),
        "write_token_configured": bool(_write_token_env(archive=True)),
        "branch": _branch_env(archive=True),
        "root": _market_root(),
        "secret_values_exposed": False,
    }


def _repo(*, write: bool = False, archive: bool = False) -> str:
    token_configured = bool(
        _write_token_env(archive=archive) if write else _read_token_env(archive=archive)
    )
    repo = _repo_env(archive=archive)
    if not token_configured or not repo:
        action = "write" if write else "read"
        scope = "archive" if archive else "audit"
        raise AuditStoreError(f"Private GitHub {scope} {action} access is not configured")
    if repo.count("/") != 1 or any(not part for part in repo.split("/")):
        env_name = "ARCHIVE_STORE_GITHUB_REPO" if archive else "AUDIT_STORE_GITHUB_REPO"
        raise AuditStoreError(f"{env_name} must have the form owner/repository")
    return repo


def _api_root() -> str:
    return (_env_first("AUDIT_STORE_GITHUB_API") or DEFAULT_GITHUB_API).rstrip("/")


def _headers(*, write: bool = False, archive: bool = False) -> dict[str, str]:
    token = _write_token_env(archive=archive) if write else _read_token_env(archive=archive)
    if not token:
        action = "write" if write else "read"
        scope = "archive" if archive else "audit"
        raise AuditStoreError(f"Private GitHub {scope} {action} token is not configured")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    }


def _api_request(
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    params: dict[str, str] | None = None,
    archive: bool = True,
) -> requests.Response:
    write = method.upper() != "GET"
    url = f"{_api_root()}/repos/{_repo(write=write, archive=archive)}/{path.lstrip('/')}"
    try:
        return requests.request(
            method,
            url,
            headers=_headers(write=write, archive=archive),
            json=payload,
            params=params,
            timeout=30,
        )
    except requests.RequestException as exc:
        raise AuditStoreError(f"GitHub archive request failed: {exc.__class__.__name__}") from exc


def _response_error(response: requests.Response, operation: str) -> AuditStoreError:
    detail = response.text[:400].replace("\n", " ")
    return AuditStoreError(
        f"GitHub archive {operation} failed: HTTP {response.status_code}: {detail}"
    )


def archive_access_check(series_id: str = "XAU_USD") -> dict[str, Any]:
    """Probe read access to the private archive and say exactly why it fails.

    Never returns or logs credentials. ``reason`` is one of OK, NOT_CONFIGURED,
    BAD_TOKEN (401), FORBIDDEN (403), NO_REPO_ACCESS (repo is 404 for this token),
    ARCHIVE_EMPTY (repo readable, series file missing), NETWORK, ERROR.
    """
    if not _archive_read_configured():
        return {"ok": False, "reason": "NOT_CONFIGURED"}
    try:
        repo_response = _api_request("GET", "", archive=True)
        if repo_response.status_code == 401:
            return {"ok": False, "reason": "BAD_TOKEN"}
        if repo_response.status_code == 403:
            return {"ok": False, "reason": "FORBIDDEN"}
        if repo_response.status_code == 404:
            return {"ok": False, "reason": "NO_REPO_ACCESS"}
        if repo_response.status_code != 200:
            return {"ok": False, "reason": "ERROR", "http_status": repo_response.status_code}
        safe_series = _series_id(series_id)
        raw = _get_file(f"{_market_root()}/{safe_series}.manifest.json", archive=True)
    except AuditStoreError as exc:
        text = str(exc)
        if "request failed:" in text and "HTTP" not in text:
            return {"ok": False, "reason": "NETWORK"}
        return {"ok": False, "reason": "ERROR"}
    if raw is None:
        return {"ok": False, "reason": "ARCHIVE_EMPTY", "series_id": series_id}
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"ok": False, "reason": "ERROR"}
    return {
        "ok": True,
        "reason": "OK",
        "series_id": series_id,
        "last_observation_date": manifest.get("last_observation_date"),
    }


def _github_url(relative_path: str, *, archive: bool = False) -> str:
    repo = _repo(write=True, archive=archive)
    encoded_path = quote(relative_path.strip("/"), safe="/")
    return f"{_api_root()}/repos/{repo}/contents/{encoded_path}"


def _put_file(relative_path: str, content: bytes, message: str, *, archive: bool = False) -> dict[str, Any]:
    """Legacy Contents API writer used by Streamlit run-artifact publishing."""
    branch = _branch_env(archive=archive)
    payload = {
        "message": message,
        "content": base64.b64encode(content).decode("ascii"),
        "branch": branch,
    }
    url = _github_url(relative_path, archive=archive)
    headers = _headers(write=True, archive=archive)
    try:
