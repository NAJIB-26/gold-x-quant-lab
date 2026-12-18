"""Secure GitHub-backed storage for run artifacts and verified market history.

Run artifacts retain the legacy GitHub Contents API layout. Verified market
series live in a separate archive repository/root and are committed as a CSV +
manifest pair using Git's data API, so readers never observe half an update.
Credentials are read from environment variables only and are never returned in
status objects or included in raised HTTP error messages.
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
REQUEST_TIMEOUT_SECONDS = 30

# Owner and repository names are GitHub path components, not arbitrary URLs.
_REPOSITORY_PART = re.compile(r"^[A-Za-z0-9_.-]+$")
_SERIES_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class AuditStoreError(RuntimeError):
    """A durable GitHub store could not accept or verify an artifact."""


class MarketArchiveConflict(AuditStoreError):
    """The target branch changed while a market archive was being updated."""


def _env_first(*names: str) -> str:
    """Return the first non-empty, trimmed environment value."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _repo_env(*, archive: bool = False) -> str:
    names = ("ARCHIVE_STORE_GITHUB_REPO", "AUDIT_STORE_GITHUB_REPO") if archive else (
        "AUDIT_STORE_GITHUB_REPO",
    )
    return _env_first(*names)


def _branch_env(*, archive: bool = False) -> str:
    names = ("ARCHIVE_STORE_GITHUB_BRANCH", "AUDIT_STORE_GITHUB_BRANCH") if archive else (
        "AUDIT_STORE_GITHUB_BRANCH",
    )
    return _env_first(*names) or DEFAULT_AUDIT_BRANCH


def _read_token_env(*, archive: bool = False) -> str:
    """Resolve read credentials, always preferring archive-specific names.

    In particular, an archive write token must not be shadowed by a stale
    legacy AUDIT_STORE_GITHUB_READ_TOKEN. A dedicated archive read token remains
    first, followed by the archive's general token, then legacy fallbacks.
    """
    names = (
        "ARCHIVE_STORE_GITHUB_READ_TOKEN",
        "ARCHIVE_STORE_GITHUB_TOKEN",
        "AUDIT_STORE_GITHUB_READ_TOKEN",
        "AUDIT_STORE_GITHUB_TOKEN",
    ) if archive else (
        "AUDIT_STORE_GITHUB_READ_TOKEN",
        "AUDIT_STORE_GITHUB_TOKEN",
    )
    return _env_first(*names)


def _write_token_env(*, archive: bool = False) -> str:
    names = ("ARCHIVE_STORE_GITHUB_TOKEN", "AUDIT_STORE_GITHUB_TOKEN") if archive else (
        "AUDIT_STORE_GITHUB_TOKEN",
    )
    return _env_first(*names)


def _configured() -> bool:
    """Whether the legacy run-artifact writer has its repository and token."""
    return bool(_write_token_env() and _repo_env())


def _archive_write_configured() -> bool:
    return bool(_write_token_env(archive=True) and _repo_env(archive=True))


def _archive_read_configured() -> bool:
    return bool(_read_token_env(archive=True) and _repo_env(archive=True))


def _market_root() -> str:
    root = _env_first(
        "ARCHIVE_STORE_MARKET_DATA_ROOT", "AUDIT_STORE_MARKET_DATA_ROOT"
    ) or DEFAULT_MARKET_DATA_ROOT
    root = root.strip("/")
    if not root or any(part in {".", ".."} for part in root.split("/")):
        raise AuditStoreError("Invalid market archive root configuration")
    return root


def audit_store_status() -> dict[str, Any]:
    """Return non-secret diagnostics for the run-artifact store."""
    repo = _repo_env()
    return {
        "backend": "github_contents" if _configured() else "local_only",
        "configured": _configured(),
        "repository": repo or None,
        "repository_configured": bool(repo),
        "token_configured": bool(_write_token_env()),
        "branch": _branch_env(),
        "root": _env_first("AUDIT_STORE_GITHUB_ROOT") or DEFAULT_AUDIT_ROOT,
        "market_data_root": _market_root(),
        "secret_values_exposed": False,
    }


def market_archive_status() -> dict[str, Any]:
    """Return archive readiness metadata without reading or revealing credentials."""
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


def _validated_repo(*, archive: bool, write: bool) -> str:
    token = _write_token_env(archive=archive) if write else _read_token_env(archive=archive)
    repo = _repo_env(archive=archive)
    if not token or not repo:
        action = "write" if write else "read"
        scope = "archive" if archive else "audit"
        raise AuditStoreError(f"Private GitHub {scope} {action} access is not configured")
    parts = repo.split("/")
    if (
        len(parts) != 2
        or any(not part or part in {".", ".."} or not _REPOSITORY_PART.fullmatch(part) for part in parts)
    ):
        variable = "ARCHIVE_STORE_GITHUB_REPO" if archive else "AUDIT_STORE_GITHUB_REPO"
        raise AuditStoreError(f"{variable} must have the form owner/repository")
    return repo


def _api_root(*, archive: bool = False) -> str:
    names = ("ARCHIVE_STORE_GITHUB_API", "AUDIT_STORE_GITHUB_API") if archive else (
        "AUDIT_STORE_GITHUB_API",
    )
    return (_env_first(*names) or DEFAULT_GITHUB_API).rstrip("/")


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
    """Make a bounded-time GitHub REST call without logging its credentials."""
    verb = method.upper()
    write = verb != "GET"
    repo = _validated_repo(archive=archive, write=write)
    url = f"{_api_root(archive=archive)}/repos/{repo}"
    if path:
        url += "/" + path.lstrip("/")
    try:
        return requests.request(
            verb,
            url,
            headers=_headers(write=write, archive=archive),
            json=payload,
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        # Do not include exception text: some HTTP libraries embed request URLs.
        raise AuditStoreError(
            f"GitHub archive request failed: {exc.__class__.__name__}"
        ) from exc


def _response_error(response: requests.Response, operation: str) -> AuditStoreError:
    """Build a safe error that reports status but never echoes response bodies."""
    status = getattr(response, "status_code", "unknown")
    return AuditStoreError(f"GitHub archive {operation} failed: HTTP {status}")


def _series_id(series_id: str) -> str:
    if not isinstance(series_id, str) or not _SERIES_ID.fullmatch(series_id):
        raise ValueError("series_id must contain only letters, numbers, underscores, or hyphens")
    return series_id


def _series_paths(series_id: str) -> tuple[str, str]:
    safe_id = _series_id(series_id)
    base = f"{_market_root()}/{safe_id}"
    return f"{base}.csv", f"{base}.manifest.json"


def _get_file(relative_path: str, *, archive: bool = True) -> bytes | None:
    """Fetch one GitHub Contents API file; a missing path returns ``None``."""
    if not isinstance(relative_path, str) or not relative_path.strip("/"):
        raise ValueError("relative_path must not be empty")
    path = quote(relative_path.strip("/"), safe="/")
    response = _api_request(
        "GET",
        f"contents/{path}",
        params={"ref": _branch_env(archive=archive)},
        archive=archive,
    )
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise _response_error(response, "read file")
    try:
        payload = response.json()
    except (ValueError, AttributeError) as exc:
        raise AuditStoreError("GitHub returned invalid JSON for an archive file") from exc
    if not isinstance(payload, dict) or payload.get("encoding") != "base64":
        raise AuditStoreError("GitHub returned an unsupported archive-file encoding")
    encoded = payload.get("content")
    if not isinstance(encoded, str):
        raise AuditStoreError("GitHub returned no content for an archive file")
    try:
        return base64.b64decode("".join(encoded.split()), validate=True)
    except (ValueError, TypeError) as exc:
        raise AuditStoreError("GitHub returned invalid base64 archive content") from exc


def archive_access_check(series_id: str = "XAU_USD") -> dict[str, Any]:
    """Probe private-repository and manifest read access without leaking secrets.

    ``reason`` is one of NOT_CONFIGURED, BAD_TOKEN, FORBIDDEN, NO_REPO_ACCESS,
    ARCHIVE_EMPTY, NETWORK, ERROR, or OK. GitHub may intentionally return 404
    for a private repository that the token cannot access.
    """
    safe_series = _series_id(series_id)
    if not _archive_read_configured():
        return {"ok": False, "reason": "NOT_CONFIGURED", "series_id": safe_series}
    try:
        repo_response = _api_request("GET", "", archive=True)
        if repo_response.status_code == 401:
            return {"ok": False, "reason": "BAD_TOKEN", "series_id": safe_series}
        if repo_response.status_code == 403:
            return {"ok": False, "reason": "FORBIDDEN", "series_id": safe_series}
        if repo_response.status_code == 404:
            return {"ok": False, "reason": "NO_REPO_ACCESS", "series_id": safe_series}
        if repo_response.status_code != 200:
            return {
                "ok": False,
                "reason": "ERROR",
                "series_id": safe_series,
                "http_status": int(repo_response.status_code),
            }
        _, manifest_path = _series_paths(safe_series)
        raw_manifest = _get_file(manifest_path, archive=True)
    except AuditStoreError as exc:
        if "request failed:" in str(exc):
            return {"ok": False, "reason": "NETWORK", "series_id": safe_series}
        return {"ok": False, "reason": "ERROR", "series_id": safe_series}
    if raw_manifest is None:
        return {"ok": False, "reason": "ARCHIVE_EMPTY", "series_id": safe_series}
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"ok": False, "reason": "ERROR", "series_id": safe_series}
    if not isinstance(manifest, dict):
        return {"ok": False, "reason": "ERROR", "series_id": safe_series}
    return {
        "ok": True,
        "reason": "OK",
        "series_id": safe_series,
        "last_observation_date": manifest.get("last_observation_date"),
    }


def _github_url(relative_path: str, *, archive: bool = False) -> str:
    repo = _validated_repo(archive=archive, write=True)
    encoded_path = quote(relative_path.strip("/"), safe="/")
    return f"{_api_root(archive=archive)}/repos/{repo}/contents/{encoded_path}"


def _put_file(
    relative_path: str,
    content: bytes,
    message: str,
    *,
    archive: bool = False,
) -> dict[str, Any]:
    """Legacy Contents API writer used by Streamlit run-artifact publishing."""
    payload = {
        "message": message,
        "content": base64.b64encode(content).decode("ascii"),
        "branch": _branch_env(archive=archive),
    }
    url = _github_url(relative_path, archive=archive)
    headers = _headers(write=True, archive=archive)
    try:
        response = requests.put(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        if response.status_code in {409, 422}:
            current = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
            if current.status_code == 200:
                current_sha = current.json().get("sha")
                if current_sha:
                    payload["sha"] = current_sha
                    response = requests.put(
                        url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_SECONDS
                    )
    except requests.RequestException as exc:
        raise AuditStoreError(f"GitHub audit upload failed: {exc.__class__.__name__}") from exc
    if response.status_code not in {200, 201}:
        raise _response_error(response, "audit upload")
    if not response.content:
        return {}
    try:
        result = response.json()
    except (ValueError, AttributeError) as exc:
        raise AuditStoreError("GitHub returned invalid JSON after audit upload") from exc
    return result if isinstance(result, dict) else {}


def publish_run(run_root: str | os.PathLike[str], run_id: str) -> dict[str, Any]:
    """Publish run artifacts and a completion marker last."""
    if not _configured():
        return {**audit_store_status(), "status": "NOT_CONFIGURED"}
    if not isinstance(run_id, str) or not run_id.strip() or "/" in run_id or "\\" in run_id:
        raise ValueError("run_id must be a non-empty path-safe identifier")
    root = Path(run_root)
    if not root.is_dir():
        raise AuditStoreError("run artifact directory does not exist")
    files = sorted(
        path for path in root.iterdir() if path.is_file() and path.name != ".gitkeep"
    )
    if not files:
        raise AuditStoreError("run artifact directory is empty")
    remote_root = f"{_env_first('AUDIT_STORE_GITHUB_ROOT') or DEFAULT_AUDIT_ROOT}/{run_id}"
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


def _csv_bytes(rows: Sequence[Mapping[str, str]], columns: Sequence[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(columns),
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _parse_csv_header(content: bytes, expected_columns: Sequence[str], path: str) -> None:
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8"), newline=""))
        header = next(reader)
    except (UnicodeDecodeError, StopIteration, csv.Error) as exc:
        raise AuditStoreError(f"Invalid CSV archive: {path}") from exc
    if not header or any(not item for item in header) or len(header) != len(set(header)):
        raise AuditStoreError(f"Invalid CSV header: {path}")
    if header != list(expected_columns):
        raise AuditStoreError(f"CSV schema does not match manifest: {path}")


def _read_verified_pair(
    series_id: str,
) -> tuple[bytes | None, dict[str, Any] | None, str, str]:
    csv_path, manifest_path = _series_paths(series_id)
    raw_csv = _get_file(csv_path)
    raw_manifest = _get_file(manifest_path)
    if raw_csv is None and raw_manifest is None:
        return None, None, csv_path, manifest_path
    if raw_csv is None or raw_manifest is None:
        raise AuditStoreError(f"Incomplete market archive for {series_id}; CSV/manifest pair is missing")
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditStoreError(f"Invalid market archive manifest for {series_id}") from exc
    if not isinstance(manifest, dict):
        raise AuditStoreError(f"Invalid market archive manifest for {series_id}")
    if manifest.get("schema_version") != MARKET_MANIFEST_VERSION or manifest.get("series_id") != series_id:
        raise AuditStoreError(f"Unsupported or mismatched market archive manifest for {series_id}")
    validation = manifest.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "PASS":
        raise AuditStoreError(f"Market archive has no passing validation record for {series_id}")
    if hashlib.sha256(raw_csv).hexdigest() != manifest.get("sha256"):
        raise AuditStoreError(f"Market archive checksum mismatch for {series_id}")
    columns = manifest.get("columns")
    date_column = manifest.get("date_column")
    if (
        not isinstance(columns, list)
        or not columns
        or not all(isinstance(column, str) and column for column in columns)
        or date_column not in columns
    ):
        raise AuditStoreError(f"Invalid column metadata for {series_id}")
    _parse_csv_header(raw_csv, columns, csv_path)
    if "row_count" in manifest:
        try:
            row_count = sum(1 for _ in csv.reader(io.StringIO(raw_csv.decode("utf-8"), newline=""))) - 1
        except (UnicodeDecodeError, csv.Error) as exc:
            raise AuditStoreError(f"Invalid CSV archive: {csv_path}") from exc
        if row_count != manifest["row_count"]:
            raise AuditStoreError(f"CSV row count does not match manifest for {series_id}")
    return raw_csv, manifest, csv_path, manifest_path


def read_verified_market_series(series_id: str) -> tuple[bytes, dict[str, Any]]:
    """Read a verified CSV/manifest pair; fail closed if absent or corrupted."""
    safe_id = _series_id(series_id)
    raw_csv, manifest, _, _ = _read_verified_pair(safe_id)
    if raw_csv is None or manifest is None:
        raise FileNotFoundError(f"Verified market series is not archived: {safe_id}")
    return raw_csv, manifest


def _daily_key(value: Any) -> str:
    """Normalize an ISO date or timestamp to its calendar date."""
    text = str(value).strip()
    try:
        if len(text) == 10:
            return date.fromisoformat(text).isoformat()
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date().isoformat()
    except ValueError as exc:
        raise ValueError("Observation date must be an ISO date or timestamp") from exc


def _validated_observations(
    observations: Iterable[Mapping[str, Any]], date_column: str
) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    columns: list[str] | None = None
    seen: set[str] = set()
    for source_row in observations:
        if not isinstance(source_row, Mapping) or not source_row:
            raise ValueError("Each observation must be a non-empty mapping")
        row = {
            str(key): "" if value is None else str(value).strip()
            for key, value in source_row.items()
        }
        if columns is None:
            columns = list(row)
        elif list(row) != columns:
            raise ValueError("All observations must have the same non-empty column order")
        if date_column not in row:
            raise ValueError(f"Missing date column: {date_column}")
        if any(not value for value in row.values()):
            raise ValueError("New observations must not contain blank or missing values")
        row[date_column] = _daily_key(row[date_column])
        key = row[date_column]
        if key in seen:
            raise ValueError(f"Duplicate observation date in update batch: {key}")
        seen.add(key)
        for column, value in row.items():
            if column == date_column:
                continue
            try:
                number = Decimal(value)
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"New observation field {column!r} must be numeric") from exc
            if not number.is_finite():
                raise ValueError(f"New observation field {column!r} must be finite")
        rows.append(row)
    if not columns:
        return [], []
    rows.sort(key=lambda item: item[date_column])
    return rows, columns


def _commit_files(files: Mapping[str, bytes], message: str) -> None:
    """Create one Git commit containing all files and atomically advance branch."""
    if not files:
        raise ValueError("At least one file is required for an archive commit")
    branch = _branch_env(archive=True)
    encoded_branch = quote(branch, safe="")
    ref_path = f"git/ref/heads/{encoded_branch}"
    update_ref_path = f"git/refs/heads/{encoded_branch}"

    ref_response = _api_request("GET", ref_path)
    parent_sha: str | None = None
    base_tree: str | None = None
    if ref_response.status_code == 409:
        try:
            is_empty = ref_response.json().get("message") == "Git Repository is empty."
        except (ValueError, AttributeError):
            is_empty = False
        if not is_empty:
            raise _response_error(ref_response, "read branch ref")
        seed_path = f"{_market_root()}/README.md"
        seed_text = (
            "# Verified Market Data Archive\n\n"
            "This private repository stores validated market-series CSV files and manifests. "
            "The updater maintains each CSV/manifest pair atomically; do not edit generated files manually.\n"
        )
        seed_response = _api_request(
            "PUT",
            f"contents/{quote(seed_path, safe='/')}",
            payload={
                "message": "chore: initialize verified market-data archive",
                "content": base64.b64encode(seed_text.encode("utf-8")).decode("ascii"),
                "branch": branch,
            },
        )
        if seed_response.status_code not in {200, 201}:
            raise _response_error(seed_response, "initialize empty archive repository")
        ref_response = _api_request("GET", ref_path)

    if ref_response.status_code == 200:
        try:
            parent_sha = ref_response.json()["object"]["sha"]
        except (ValueError, KeyError, TypeError) as exc:
            raise AuditStoreError("GitHub returned an invalid branch reference") from exc
        commit_response = _api_request("GET", f"git/commits/{parent_sha}")
        if commit_response.status_code != 200:
            raise _response_error(commit_response, "read branch commit")
        try:
            base_tree = commit_response.json()["tree"]["sha"]
        except (ValueError, KeyError, TypeError) as exc:
            raise AuditStoreError("GitHub returned an invalid base tree") from exc
    elif ref_response.status_code != 404:
        raise _response_error(ref_response, "read branch ref")

    tree_entries: list[dict[str, str]] = []
    for path, content in files.items():
        clean_path = str(path).strip("/")
        if not clean_path or any(part in {".", ".."} for part in clean_path.split("/")):
            raise ValueError("Archive file paths must be safe repository-relative paths")
        if not isinstance(content, bytes):
            raise TypeError("Archive file content must be bytes")
        blob_response = _api_request(
            "POST",
            "git/blobs",
            payload={"content": base64.b64encode(content).decode("ascii"), "encoding": "base64"},
        )
        if blob_response.status_code != 201:
            raise _response_error(blob_response, "create blob")
        try:
            blob_sha = blob_response.json()["sha"]
        except (ValueError, KeyError, TypeError) as exc:
            raise AuditStoreError("GitHub returned an invalid blob response") from exc
        tree_entries.append({"path": clean_path, "mode": "100644", "type": "blob", "sha": blob_sha})

    tree_payload: dict[str, Any] = {"tree": tree_entries}
    if base_tree:
        tree_payload["base_tree"] = base_tree
    tree_response = _api_request("POST", "git/trees", payload=tree_payload)
    if tree_response.status_code != 201:
        raise _response_error(tree_response, "create tree")
    try:
        tree_sha = tree_response.json()["sha"]
    except (ValueError, KeyError, TypeError) as exc:
        raise AuditStoreError("GitHub returned an invalid tree response") from exc

    commit_payload: dict[str, Any] = {"message": message, "tree": tree_sha, "parents": []}
    if parent_sha:
        commit_payload["parents"] = [parent_sha]
    commit_response = _api_request("POST", "git/commits", payload=commit_payload)
    if commit_response.status_code != 201:
        raise _response_error(commit_response, "create commit")
    try:
        new_sha = commit_response.json()["sha"]
    except (ValueError, KeyError, TypeError) as exc:
        raise AuditStoreError("GitHub returned an invalid commit response") from exc

    if parent_sha:
        update_ref = _api_request(
            "PATCH", update_ref_path, payload={"sha": new_sha, "force": False}
        )
        if update_ref.status_code in {409, 422}:
            raise MarketArchiveConflict("Market archive branch changed concurrently; retry the update")
        if update_ref.status_code != 200:
            raise _response_error(update_ref, "advance branch")
    else:
        create_ref = _api_request(
            "POST",
            "git/refs",
            payload={"ref": f"refs/heads/{branch}", "sha": new_sha},
        )
        if create_ref.status_code == 422:
            raise MarketArchiveConflict("Market archive branch was initialized concurrently; retry")
        if create_ref.status_code != 201:
            raise _response_error(create_ref, "initialize branch")


def append_verified_market_series(
    series_id: str,
    observations: Iterable[Mapping[str, Any]],
    *,
    source: str,
    date_column: str,
    fetched_at: str | None = None,
    max_conflict_retries: int = 2,
) -> dict[str, Any]:
    """Validate and append unseen daily observations to the private GitHub archive.

    Existing observations are immutable. Overlap is skipped, newly accepted rows
    are validated and sorted, and each CSV/manifest pair is published together.
    """
    safe_id = _series_id(series_id)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty")
    if not isinstance(date_column, str) or not date_column or date_column.strip() != date_column:
        raise ValueError("date_column must be a non-empty column name without surrounding spaces")
    if not _archive_write_configured():
        raise AuditStoreError("Private GitHub market archive is not configured for writing")
    if not isinstance(max_conflict_retries, int) or max_conflict_retries < 0:
        raise ValueError("max_conflict_retries must be a non-negative integer")

    incoming, columns = _validated_observations(observations, date_column)
    if not incoming:
        return {
            **market_archive_status(),
            "status": "NO_NEW_DATA",
            "series_id": safe_id,
            "appended_rows": 0,
            "skipped_overlap_rows": 0,
        }
    fetched_at_utc = fetched_at or datetime.now(timezone.utc).isoformat()
    csv_path, manifest_path = _series_paths(safe_id)

    for attempt in range(max_conflict_retries + 1):
        current_csv, old_manifest, _, _ = _read_verified_pair(safe_id)
        if old_manifest is None:
            expected_columns = columns
            old_rows = 0
            first_date: str | None = None
            last_date: str | None = None
            accepted = incoming
            skipped = 0
        else:
            expected_columns = old_manifest["columns"]
            if columns != expected_columns:
                raise AuditStoreError(f"Incoming schema changed for {safe_id}; archive was not modified")
            old_rows = int(old_manifest["row_count"])
            first_date = old_manifest.get("first_observation_date")
            last_date = old_manifest.get("last_observation_date")
            if not isinstance(last_date, str):
                raise AuditStoreError(f"Archive manifest has no valid last observation date for {safe_id}")
            accepted = [row for row in incoming if row[date_column] > last_date]
            skipped = len(incoming) - len(accepted)
            if not accepted:
                return {
                    **market_archive_status(),
                    "status": "NO_NEW_DATA",
                    "series_id": safe_id,
                    "appended_rows": 0,
                    "skipped_overlap_rows": skipped,
                    "last_observation_date": last_date,
                }

        if not expected_columns or date_column not in expected_columns:
            raise ValueError(f"date_column {date_column!r} is not present in observations")
        if current_csv is None:
            new_csv = _csv_bytes(accepted, expected_columns)
            new_row_count = len(accepted)
            first_date = accepted[0][date_column]
        else:
            # Preserve all previous bytes, adding only the missing delimiter if needed.
            append_buffer = io.StringIO(newline="")
            writer = csv.DictWriter(
                append_buffer,
                fieldnames=list(expected_columns),
                lineterminator="\n",
                extrasaction="raise",
            )
            writer.writerows(accepted)
            suffix = append_buffer.getvalue().encode("utf-8")
            delimiter = b"" if current_csv.endswith((b"\n", b"\r")) else b"\n"
            new_csv = current_csv + delimiter + suffix
            new_row_count = old_rows + len(accepted)
        last_date = accepted[-1][date_column]
        manifest = {
            "schema_version": MARKET_MANIFEST_VERSION,
            "series_id": safe_id,
            "source": source.strip(),
            "date_column": date_column,
            "columns": list(expected_columns),
            "row_count": new_row_count,
            "first_observation_date": first_date,
            "last_observation_date": last_date,
            "fetched_at_utc": fetched_at_utc,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(new_csv).hexdigest(),
            "archive_path": csv_path,
            "history_policy": "append_only; existing observations are immutable",
            "validation": {
                "status": "PASS",
                "new_rows_checked": len(accepted),
                "duplicate_dates_in_new_rows": 0,
                "missing_or_non_numeric_values_in_new_rows": 0,
                "new_rows_sorted_and_after_previous_cursor": True,
                "historical_rows_revalidated": False,
            },
        }
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        try:
            _commit_files(
                {csv_path: new_csv, manifest_path: manifest_bytes},
                f"data: append verified {safe_id} observations through {last_date}",
            )
        except MarketArchiveConflict:
            if attempt >= max_conflict_retries:
                raise
            continue
        return {
            **market_archive_status(),
            "status": "UPDATED",
            "series_id": safe_id,
            "appended_rows": len(accepted),
            "skipped_overlap_rows": skipped,
            "row_count": new_row_count,
            "first_observation_date": first_date,
            "last_observation_date": last_date,
            "archive_path": csv_path,
            "manifest_path": manifest_path,
            "sha256": manifest["sha256"],
        }
    raise MarketArchiveConflict("Market archive could not be updated after concurrent changes")
