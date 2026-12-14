"""Durable storage for redacted Streamlit run artifacts.

The application writes locally first, then optionally publishes the same files to
an external GitHub audit repository. Secrets are read only from environment
variables and are never included in uploaded artifacts.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests


DEFAULT_GITHUB_API = "https://api.github.com"
DEFAULT_AUDIT_BRANCH = "main"
DEFAULT_AUDIT_ROOT = "streamlit-runs"


class AuditStoreError(RuntimeError):
    """A durable audit store could not accept a redacted run artifact."""


def _configured() -> bool:
    return bool(
        os.getenv("AUDIT_STORE_GITHUB_TOKEN", "").strip()
        and os.getenv("AUDIT_STORE_GITHUB_REPO", "").strip()
    )


def audit_store_status() -> dict[str, Any]:
    """Return non-secret configuration diagnostics for the dashboard."""
    return {
        "backend": "github_contents" if _configured() else "local_only",
        "configured": _configured(),
        "repository_configured": bool(os.getenv("AUDIT_STORE_GITHUB_REPO", "").strip()),
        "token_configured": bool(os.getenv("AUDIT_STORE_GITHUB_TOKEN", "").strip()),
        "branch": os.getenv("AUDIT_STORE_GITHUB_BRANCH", DEFAULT_AUDIT_BRANCH),
        "root": os.getenv("AUDIT_STORE_GITHUB_ROOT", DEFAULT_AUDIT_ROOT),
        "secret_values_exposed": False,
    }


def _github_url(relative_path: str) -> str:
    api = os.getenv("AUDIT_STORE_GITHUB_API", DEFAULT_GITHUB_API).rstrip("/")
    repo = os.environ["AUDIT_STORE_GITHUB_REPO"].strip()
    encoded_path = quote(relative_path.strip("/"), safe="/")
    return f"{api}/repos/{repo}/contents/{encoded_path}"


def _put_file(relative_path: str, content: bytes, message: str) -> dict[str, Any]:
    token = os.environ["AUDIT_STORE_GITHUB_TOKEN"].strip()
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    }
    payload = {
        "message": message,
        "content": base64.b64encode(content).decode("ascii"),
        "branch": os.getenv("AUDIT_STORE_GITHUB_BRANCH", DEFAULT_AUDIT_BRANCH),
    }
    url = _github_url(relative_path)
    response = requests.put(
        url,
        headers=headers,
        json=payload,
        timeout=30,
    )
    if response.status_code in {409, 422}:
        current = requests.get(url, headers=headers, timeout=30)
        if current.status_code == 200:
            current_sha = current.json().get("sha")
            if current_sha:
                payload["sha"] = current_sha
                response = requests.put(url, headers=headers, json=payload, timeout=30)
    if response.status_code not in {200, 201}:
        detail = response.text[:500].replace("\n", " ")
        raise AuditStoreError(f"GitHub audit upload failed: HTTP {response.status_code}: {detail}")
    return response.json() if response.content else {}


def publish_run(run_root: str | os.PathLike[str], run_id: str) -> dict[str, Any]:
    """Publish every local artifact, then publish a completion marker last."""
    if not _configured():
        return {**audit_store_status(), "status": "NOT_CONFIGURED"}

    root = Path(run_root)
    if not root.is_dir():
        raise AuditStoreError(f"run artifact directory does not exist: {root}")

    remote_root = f"{os.getenv('AUDIT_STORE_GITHUB_ROOT', DEFAULT_AUDIT_ROOT).strip('/')}/{run_id}"
    files = sorted(path for path in root.iterdir() if path.is_file() and path.name != ".gitkeep")
    if not files:
        raise AuditStoreError("run artifact directory is empty")

    uploaded: list[str] = []
    for path in files:
        _put_file(
            f"{remote_root}/{path.name}",
            path.read_bytes(),
            f"audit: store Streamlit run {run_id} ({path.name})",
        )
        uploaded.append(path.name)

    completion = {
        "run_id": run_id,
        "status": "PUBLISHED",
        "uploaded_files": uploaded,
        "backend": "github_contents",
        "secret_values_exposed": False,
    }
    _put_file(
        f"{remote_root}/PUBLISHED.json",
        (json.dumps(completion, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        f"audit: mark Streamlit run {run_id} published",
    )
    return {
        **audit_store_status(),
        "status": "PUBLISHED",
        "remote_root": remote_root,
        "uploaded_files": uploaded,
    }
