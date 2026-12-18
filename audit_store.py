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
    names = (
        "ARCHIVE_STORE_GITHUB_READ_TOKEN", "AUDIT_STORE_GITHUB_READ_TOKEN",
        "ARCHIVE_STORE_GITHUB_TOKEN", "AUDIT_STORE_GITHUB_TOKEN",
    ) if archive else ("AUDIT_STORE_GITHUB_READ_TOKEN", "AUDIT_STORE_GITHUB_TOKEN")
    return _env_first(*names)


def _write_token_env(*, archive: bool = False) -> str:
    names = ("ARCHIVE_STORE_GITHUB_TOKEN", "AUDIT_STORE_GITHUB_TOKEN") if archive else (
        "AUDIT_STORE_GITHUB_TOKEN",
    )
    return _env_first(*names)


def _configured() -> bool:
    """Whether the run-artifact/writer credential is configured."""
    return bool(_write_token_env() and _repo_env())


def _archive_write_configured() -> bool:
    return bool(_write_token_env(archive=True) and _repo_env(archive=True))


def _archive_read_configured() -> bool:
    return bool(_read_token_env(archive=True) and _repo_env(archive=True))


def audit_store_status() -> dict[str, Any]:
    """Return non-secret configuration diagnostics for the dashboard."""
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
    token = _write_token_env(archive=archive) if write else _read_token_env(archive=archive)
    repo = _repo_env(archive=archive)
    if not token or not repo:
        action = "write" if write else "read"
        scope = "archive" if archive else "audit"
        raise AuditStoreError(f"Private GitHub {scope} {action} access is not configured")
    if repo.count("/") != 1 or any(not part for part in repo.split("/")):
        env_name = "ARCHIVE_STORE_GITHUB_REPO" if archive else "AUDIT_STORE_GITHUB_REPO"
        raise AuditStoreError(f"{env_name} must have the form owner/repository")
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


def _api_request(method: str, path: str, *, payload: dict[str, Any] | None = None,
                 params: dict[str, str] | None = None, archive: bool = True) -> requests.Response:
    write = method.upper() != "GET"
    url = f"{_api_root(archive=archive)}/repos/{_repo(write=write, archive=archive)}/{path.lstrip('/')}"
    try:
        return requests.request(
            method, url, headers=_headers(write=write, archive=archive), json=payload, params=params, timeout=30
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
    safe_series = _series_id(series_id)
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
        raw = _get_file(f"{_market_root()}/{safe_series}.manifest.json", archive=True)
    except AuditStoreError as exc:
        text = str(exc)
        if "request failed:" in text and "HTTP" not in text:
            return {"ok": False, "reason": "NETWORK"}
        return {"ok": False, "reason": "ERROR"}
    if raw is None:
        return {"ok": False, "reason": "ARCHIVE_EMPTY", "series_id": safe_series}
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"ok": False, "reason": "ERROR"}
    return {
        "ok": True,
        "reason": "OK",
        "series_id": safe_series,
        "last_observation_date": manifest.get("last_observation_date"),
    }


def _github_url(relative_path: str, *, archive: bool = False) -> str:
    repo = _repo(write=True, archive=archive)
    encoded_path = quote(relative_path.strip("/"), safe="/")
    return f"{_api_root(archive=archive)}/repos/{repo}/contents/{encoded_path}"


def _put_file(relative_path: str, content: bytes, message: str, *, archive: bool = False) -> dict[str, Any]:
    """Legacy Contents API writer used by Streamlit run-artifact publishing."""
    payload = {
        "message": message,
        "content": base64.b64encode(content).decode("ascii"),
        "branch": _branch_env(archive=archive),
    }
    url = _github_url(relative_path, archive=archive)
    headers = _headers(write=True, archive=archive)
    try:
        response = requests.put(url, headers=headers, json=payload, timeout=30)
        if response.status_code in {409, 422}:
            current = requests.get(url, headers=headers, timeout=30)
            if current.status_code == 200:
                current_sha = current.json().get("sha")
                if current_sha:
                    payload["sha"] = current_sha
                    response = requests.put(url, headers=headers, json=payload, timeout=30)
    except requests.RequestException as exc:
        raise AuditStoreError(f"GitHub audit upload failed: {exc.__class__.__name__}") from exc
    if response.status_code not in {200, 201}:
        raise _response_error(response, "audit upload")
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


def _market_root() -> str:
    root = _env_first("ARCHIVE_STORE_MARKET_DATA_ROOT", "AUDIT_STORE_MARKET_DATA_ROOT") or DEFAULT_MARKET_DATA_ROOT
    root = root.strip("/")
    if not root or any(part in {".", ".."} for part in root.split("/")):
        raise AuditStoreError("Invalid ARCHIVE_STORE_MARKET_DATA_ROOT/AUDIT_STORE_MARKET_DATA_ROOT")
    return root


def _series_id(series_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", series_id):
        raise ValueError("series_id must contain only letters, numbers, underscores, or hyphens")
    return series_id


def _series_paths(series_id: str) -> tuple[str, str]:
    series_id = _series_id(series_id)
    base = f"{_market_root()}/{series_id}"
    return f"{base}.csv", f"{base}.manifest.json"


def _get_file(relative_path: str, *, archive: bool = True) -> bytes | None:
    branch = _branch_env(archive=archive)
    encoded_path = quote(relative_path.strip("/"), safe="/")
    response = _api_request(
        "GET", f"contents/{encoded_path}", params={"ref": branch}, archive=archive
    )
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise _response_error(response, f"read {relative_path}")
    payload = response.json()
    if payload.get("encoding") != "base64" or not payload.get("content"):
        raise AuditStoreError(f"GitHub returned an unsupported encoding for {relative_path}")
    try:
        return base64.b64decode(payload["content"], validate=False)
    except (ValueError, TypeError) as exc:
        raise AuditStoreError(f"Invalid base64 content for {relative_path}") from exc


def _commit_files(files: Mapping[str, bytes], message: str) -> None:
    """Commit multiple archive files in one ref update (atomic from readers' view)."""
    branch = _branch_env(archive=True)
    branch_path = quote(branch, safe="/")
    get_ref_path = f"git/ref/heads/{branch_path}"
    update_ref_path = f"git/refs/heads/{branch_path}"
    ref_response = _api_request("GET", get_ref_path)
    parent_sha: str | None = None
    base_tree: str | None = None
    if ref_response.status_code == 409:
        try:
            empty_repository = ref_response.json().get("message") == "Git Repository is empty."
        except (ValueError, AttributeError):
            empty_repository = False
        if not empty_repository:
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
        ref_response = _api_request("GET", get_ref_path)

    if ref_response.status_code == 200:
        parent_sha = ref_response.json()["object"]["sha"]
        commit_response = _api_request("GET", f"git/commits/{parent_sha}")
        if commit_response.status_code != 200:
            raise _response_error(commit_response, "read branch commit")
        base_tree = commit_response.json()["tree"]["sha"]
    elif ref_response.status_code != 404:
        raise _response_error(ref_response, "read branch ref")

    tree_entries: list[dict[str, str]] = []
    for path, content in files.items():
        blob_response = _api_request(
            "POST", "git/blobs",
            payload={"content": base64.b64encode(content).decode("ascii"), "encoding": "base64"},
        )
        if blob_response.status_code != 201:
            raise _response_error(blob_response, "create blob")
        tree_entries.append({
            "path": path,
            "mode": "100644",
            "type": "blob",
            "sha": blob_response.json()["sha"],
        })

    tree_payload: dict[str, Any] = {"tree": tree_entries}
    if base_tree:
        tree_payload["base_tree"] = base_tree
    tree_response = _api_request("POST", "git/trees", payload=tree_payload)
    if tree_response.status_code != 201:
        raise _response_error(tree_response, "create tree")

    commit_payload: dict[str, Any] = {
        "message": message,
        "tree": tree_response.json()["sha"],
        "parents": [parent_sha] if parent_sha else [],
    }
    new_commit = _api_request("POST", "git/commits", payload=commit_payload)
    if new_commit.status_code != 201:
        raise _response_error(new_commit, "create commit")
    new_sha = new_commit.json()["sha"]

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
            "POST", "git/refs", payload={"ref": f"refs/heads/{branch}", "sha": new_sha}
        )
        if create_ref.status_code == 422:
            raise MarketArchiveConflict("Market archive branch was initialized concurrently; retry")
        if create_ref.status_code != 201:
            raise _response_error(create_ref, "initialize branch")


def _daily_key(value: Any) -> str:
    """Normalize a daily observation timestamp to its provider-local calendar date."""
    text = str(value).strip()
    try:
        if len(text) == 10:
            return date.fromisoformat(text).isoformat()
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.date().isoformat()
    except ValueError as exc:
        raise ValueError(f"Observation date must be an ISO date or timestamp: {text!r}") from exc


def _csv_bytes(rows: Sequence[Mapping[str, str]], columns: Sequence[str]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _parse_csv_header(content: bytes, expected_columns: Sequence[str], path: str) -> None:
    try:
        header = next(csv.reader(io.StringIO(content.decode("utf-8"), newline="")))
    except (UnicodeDecodeError, StopIteration, csv.Error) as exc:
        raise AuditStoreError(f"Invalid CSV archive: {path}") from exc
    if header != list(expected_columns):
        raise AuditStoreError(f"CSV schema does not match manifest: {path}")


def _read_verified_pair(series_id: str) -> tuple[bytes | None, dict[str, Any] | None, str, str]:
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
    if manifest.get("schema_version") != MARKET_MANIFEST_VERSION or manifest.get("series_id") != series_id:
        raise AuditStoreError(f"Unsupported or mismatched market archive manifest for {series_id}")
    if manifest.get("validation", {}).get("status") != "PASS":
        raise AuditStoreError(f"Market archive has no passing validation record for {series_id}")
    if hashlib.sha256(raw_csv).hexdigest() != manifest.get("sha256"):
        raise AuditStoreError(f"Market archive checksum mismatch for {series_id}")
    columns = manifest.get("columns")
    if not isinstance(columns, list) or not columns or manifest.get("date_column") not in columns:
        raise AuditStoreError(f"Invalid column metadata for {series_id}")
    _parse_csv_header(raw_csv, columns, csv_path)
    return raw_csv, manifest, csv_path, manifest_path


def read_verified_market_series(series_id: str) -> tuple[bytes, dict[str, Any]]:
    """Read a previously verified CSV and manifest; fail closed on missing/corrupt state."""
    raw_csv, manifest, _, _ = _read_verified_pair(_series_id(series_id))
    if raw_csv is None or manifest is None:
        raise FileNotFoundError(f"Verified market series is not archived: {series_id}")
    return raw_csv, manifest


def append_verified_market_series(
    series_id: str,
    observations: Iterable[Mapping[str, Any]],
    *,
    source: str,
    date_column: str,
    fetched_at: str | None = None,
    max_conflict_retries: int = 2,
) -> dict[str, Any]:
    """Validate and append only unseen daily observations to a private GitHub archive.

    Existing observations are immutable. Incoming rows at or before the manifest's
    last date are treated as overlap and skipped; only later rows are validated and
    appended. A CSV and its manifest are committed atomically in one Git commit.
    """
    series_id = _series_id(series_id)
    if not source.strip():
        raise ValueError("source must be non-empty")
    if not date_column or date_column.strip() != date_column:
        raise ValueError("date_column must be a non-empty column name without surrounding spaces")
    if not _archive_write_configured():
        raise AuditStoreError("Private GitHub market archive is not configured")

    fetched_at_utc = fetched_at or datetime.now(timezone.utc).isoformat()
    incoming: list[dict[str, str]] = []
    columns: list[str] | None = None
    seen: set[str] = set()
    for source_row in observations:
        row = {str(key): "" if value is None else str(value).strip() for key, value in source_row.items()}
        if columns is None:
            columns = list(row.keys())
        if not row or list(row.keys()) != columns:
            raise ValueError("All observations must have the same non-empty column order")
        if date_column not in row:
            raise ValueError(f"Missing date column: {date_column}")
        if any(not value for value in row.values()):
            raise ValueError("New observations must not contain blank or missing values")
        normalized_date = _daily_key(row[date_column])
        row[date_column] = normalized_date
        for column, value in row.items():
            if column == date_column:
                continue
            try:
                numeric_value = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError(f"New observation field {column!r} must be numeric") from exc
            if not numeric_value.is_finite():
                raise ValueError(f"New observation field {column!r} must be finite")
        if normalized_date in seen:
            raise ValueError(f"Duplicate observation date in update batch: {normalized_date}")
        seen.add(normalized_date)
        incoming.append(row)

    if not incoming:
        return {
            **market_archive_status(),
            "status": "NO_NEW_DATA",
            "series_id": series_id,
            "appended_rows": 0,
            "skipped_overlap_rows": 0,
        }
    if max_conflict_retries < 0:
        raise ValueError("max_conflict_retries must be non-negative")

    incoming.sort(key=lambda row: row[date_column])
    csv_path, manifest_path = _series_paths(series_id)
    for attempt in range(max_conflict_retries + 1):
        current_csv, old_manifest, _, _ = _read_verified_pair(series_id)
        if old_manifest is None:
            expected_columns = columns
            old_rows = 0
            first_date = None
            last_date = None
            combined = incoming
            skipped = 0
        else:
            expected_columns = old_manifest["columns"]
            if list(columns or []) != expected_columns:
                raise AuditStoreError(f"Incoming schema changed for {series_id}; archive was not modified")
            old_rows = int(old_manifest["row_count"])
            first_date = old_manifest["first_observation_date"]
            last_date = old_manifest["last_observation_date"]
            assert current_csv is not None
            accepted = [row for row in incoming if row[date_column] > last_date]
            skipped = len(incoming) - len(accepted)
            if not accepted:
                return {
                    **market_archive_status(),
                    "status": "NO_NEW_DATA",
                    "series_id": series_id,
                    "appended_rows": 0,
                    "skipped_overlap_rows": skipped,
                    "last_observation_date": last_date,
                }
            combined = accepted

        if not expected_columns or date_column not in expected_columns:
            raise ValueError(f"date_column {date_column!r} is not present in observations")
        if current_csv is None:
            new_csv = _csv_bytes(combined, expected_columns)
            new_row_count = len(combined)
            first_date = combined[0][date_column]
        else:
            # Preserve the existing CSV bytes exactly; validate only its integrity hash
            # and schema, then append newly validated rows without rewriting history.
            append_buffer = io.StringIO(newline="")
            writer = csv.DictWriter(append_buffer, fieldnames=list(expected_columns), lineterminator="\n", extrasaction="raise")
            writer.writerows(combined)
            suffix = append_buffer.getvalue().encode("utf-8")
            separator = b"" if current_csv.endswith((b"\n", b"\r")) else b"\n"
            new_csv = current_csv + separator + suffix
            new_row_count = old_rows + len(combined)
        last_date = combined[-1][date_column]
        manifest = {
            "schema_version": MARKET_MANIFEST_VERSION,
            "series_id": series_id,
            "source": source,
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
                "new_rows_checked": len(combined),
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
                f"data: append verified {series_id} observations through {last_date}",
            )
        except MarketArchiveConflict:
            if attempt >= max_conflict_retries:
                raise
            continue
        return {
            **market_archive_status(),
            "status": "UPDATED",
            "series_id": series_id,
            "appended_rows": len(combined),
            "skipped_overlap_rows": skipped,
            "row_count": new_row_count,
            "first_observation_date": first_date,
            "last_observation_date": last_date,
            "archive_path": csv_path,
            "manifest_path": manifest_path,
            "sha256": manifest["sha256"],
        }
    raise MarketArchiveConflict("Market archive could not be updated after concurrent changes")
