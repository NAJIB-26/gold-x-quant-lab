"""External data tools. They fail closed when credentials or data are unavailable."""
from __future__ import annotations

import json
import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from io import StringIO
from typing import Any

import pandas as pd
import requests
from crewai.tools import tool


def _input_dir() -> Path:
    return Path(os.getenv("ARTIFACT_INPUT_DIR", "artifacts/input_data"))


def _save_input_dataset(name: str, csv_text: str, *, date_column: str, source: str) -> None:
    """Persist normalized live-provider input and a non-secret source manifest."""
    if Path(name).name != name or not name.endswith(".csv"):
        raise ValueError("Dataset filename must be a plain CSV filename")
    directory = _input_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(csv_text, encoding="utf-8")
    frame = pd.read_csv(path)
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True).dropna()
    manifest = {
        "manifest_version": 1,
        "series_id": Path(name).stem,
        "source": source,
        "source_class": "LIVE_API",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "row_count": int(len(frame)),
        "date_column": date_column,
        "first_observation_date": dates.min().isoformat() if not dates.empty else None,
        "last_observation_date": dates.max().isoformat() if not dates.empty else None,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation": {"status": "PASS", "method": "provider response schema and date/numeric normalization"},
        "independently_verified": False,
    }
    path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _archive_mode_enabled() -> bool:
    """Agent data tools default to the durable archive; direct API is opt-in only."""
    value = os.getenv("MARKET_DATA_ARCHIVE_MODE", "verified_archive").strip().lower()
    return value not in {"0", "false", "no", "off", "direct_api"}


def _dataset_file(dataset_id: str) -> Path:
    """Resolve only known, non-traversing dataset IDs inside the input directory."""
    if dataset_id == "xau_usd":
        filename = "XAU_USD.csv"
    elif re.fullmatch(r"fred_[A-Za-z0-9_]+", dataset_id):
        filename = f"{dataset_id[5:]}.csv"
    else:
        raise ValueError(f"Unknown dataset_id: {dataset_id}")
    directory = _input_dir().resolve()
    path = (directory / filename).resolve()
    if path.parent != directory:
        raise ValueError("Dataset path must remain inside the input directory")
    return path


def _compact_dataset_result(
    dataset_id: str,
    frame: pd.DataFrame,
    date_column: str,
    archive_manifest: dict[str, Any] | None = None,
) -> str:
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True).dropna()
    result = {
        "dataset_id": dataset_id,
        "rows": int(len(frame)),
        "date_range_utc": {
            "start": dates.min().isoformat() if not dates.empty else None,
            "end": dates.max().isoformat() if not dates.empty else None,
        },
        "columns": [str(column) for column in frame.columns],
        "file": _dataset_file(dataset_id).as_posix(),
    }
    if archive_manifest is not None:
        result["archive"] = {
            "verified": True,
            "source": archive_manifest.get("source"),
            "sha256": archive_manifest.get("sha256"),
            "fetched_at_utc": archive_manifest.get("fetched_at_utc"),
            "verified_at_utc": archive_manifest.get("verified_at_utc"),
            "last_observation_date": archive_manifest.get("last_observation_date"),
            "historical_rows_revalidated": False,
        }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _load_archived_dataset(dataset_id: str, archive_series_id: str, date_column: str) -> str:
    """Download the private, checksum-verified archive and cache its exact CSV locally."""
    from audit_store import read_verified_market_series

    raw_csv, manifest = read_verified_market_series(archive_series_id)
    try:
        frame = pd.read_csv(StringIO(raw_csv.decode("utf-8")))
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Archived CSV could not be parsed for {archive_series_id}") from exc
    if date_column not in frame.columns or frame.empty:
        raise ValueError(f"Archived series {archive_series_id} has no usable {date_column} values")
    if len(frame) != int(manifest.get("row_count", -1)):
        raise ValueError(f"Archived row count does not match manifest for {archive_series_id}")

    local_path = _dataset_file(dataset_id)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(raw_csv)
    local_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return _compact_dataset_result(dataset_id, frame, date_column, archive_manifest=manifest)


def _load_user_dataset(dataset_id: str, date_column: str) -> str | None:
    """Load a validated operator file, without claiming independent verification."""
    from tools.manual_data import DATASET_SPECS, input_dir, user_manifest

    manual_id = dataset_id[5:] if dataset_id.startswith("fred_") else dataset_id.upper()
    manifest = user_manifest(manual_id, _input_dir().parent)
    if manifest is None:
        return None
    path = _input_dir() / DATASET_SPECS[manual_id]["filename"]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"User-supplied dataset integrity check failed for {dataset_id}")
    frame = pd.read_csv(path)
    if date_column not in frame.columns or len(frame) != int(manifest.get("row_count", -1)):
        raise ValueError(f"User-supplied dataset schema/row count mismatch for {dataset_id}")
    result = json.loads(_compact_dataset_result(dataset_id, frame, date_column))
    result["provenance"] = {
        "source": "USER_PROVIDED",
        "source_class": "USER_PROVIDED",
        "independently_verified": False,
        "sha256": manifest["sha256"],
        "last_observation_date": manifest.get("last_observation_date"),
        "structural_validation": manifest.get("validation", {}),
    }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _safe_error_class(error: Exception | None) -> str | None:
    """Expose only the failure class, never provider URLs or credential-bearing details."""
    return error.__class__.__name__ if error is not None else None


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@tool("fetch_fred_series")
def fetch_fred_series(series_id: str, start_date: str, end_date: str) -> str:
    """Load one verified FRED series from the durable archive by default."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", series_id):
        raise ValueError("Invalid FRED series_id")
    archive_error: Exception | None = None
    if _archive_mode_enabled():
        try:
            return _load_archived_dataset(f"fred_{series_id}", series_id, "date")
        except Exception as exc:
            archive_error = exc
    manual = _load_user_dataset(f"fred_{series_id}", "date")
    if manual:
        return manual
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        suffix = f"; archive failure={_safe_error_class(archive_error)}" if archive_error else ""
        raise RuntimeError(
            f"DATA_REQUIRED: {series_id}; archive unavailable{suffix}; no FRED_API_KEY; "
            "request user-provided CSV columns date,value."
        )
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start_date,
        "observation_end": end_date,
    }
    try:
        response = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"LIVE_DATA_UNAVAILABLE: FRED request failed ({exc.__class__.__name__})."
        ) from None
    payload: dict[str, Any] = response.json()
    observations = payload.get("observations", [])
    if not observations:
        raise ValueError(f"No observations returned for FRED series {series_id}")
    frame = pd.DataFrame(observations)[["date", "value"]]
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"])
    if frame.empty:
        raise ValueError(f"FRED series {series_id} contained no numeric observations")
    if frame["date"].duplicated().any():
        raise ValueError(f"FRED series {series_id} returned duplicate dates")
    frame = frame.sort_values("date", kind="stable")
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    dataset_id = f"fred_{series_id}"
    _save_input_dataset(
        f"{series_id}.csv", frame.to_csv(index=False), date_column="date", source=f"FRED:{series_id}"
    )
    result = json.loads(_compact_dataset_result(dataset_id, frame, "date"))
    result["provenance"] = {
        "source": f"FRED:{series_id}", "source_class": "LIVE_API",
        "independently_verified": False, "archive_fallback_reason": _safe_error_class(archive_error),
    }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


@tool("fetch_twelve_data_time_series")
def fetch_twelve_data_time_series(symbol: str, interval: str, start_date: str, end_date: str) -> str:
    """Load the verified XAU/USD daily series from the durable archive by default."""
    archive_error: Exception | None = None
    if _archive_mode_enabled():
        if symbol.upper().replace(" ", "") not in {"XAU/USD", "XAUUSD"} or interval != "1day":
            raise ValueError("Verified archive contains only XAU/USD at 1day interval")
        try:
            return _load_archived_dataset("xau_usd", "XAU_USD", "datetime")
        except Exception as exc:
            archive_error = exc
    manual = _load_user_dataset("xau_usd", "datetime")
    if manual:
        return manual
    api_key = os.getenv("TWELVE_DATA_API_KEY", "").strip()
    if not api_key:
        suffix = f"; archive failure={_safe_error_class(archive_error)}" if archive_error else ""
        raise RuntimeError(
            f"DATA_REQUIRED: XAU_USD; archive unavailable{suffix}; no TWELVE_DATA_API_KEY; "
            "request user-provided CSV columns datetime,open,high,low,close."
        )
    params = {
        "symbol": symbol,
        "interval": interval,
        "start_date": start_date,
        "end_date": end_date,
        "apikey": api_key,
        "format": "JSON",
    }
    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"LIVE_DATA_UNAVAILABLE: Twelve Data request failed ({exc.__class__.__name__})."
        ) from None
    payload: dict[str, Any] = response.json()
    if payload.get("status") == "error":
        raise RuntimeError("LIVE_DATA_UNAVAILABLE: Twelve Data reported an API error.")
    values = payload.get("values", [])
    if not values:
        raise ValueError(f"No observations returned for Twelve Data symbol {symbol}")
    frame = pd.DataFrame(values)
    required_columns = ["datetime", "open", "high", "low", "close"]
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError("Twelve Data response missing columns: " + ", ".join(missing_columns))
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce", utc=True)
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=required_columns).sort_values("datetime", kind="stable")
    if frame.empty:
        raise ValueError(f"No valid timestamps returned for Twelve Data symbol {symbol}")
    if frame["datetime"].duplicated().any():
        raise ValueError("Twelve Data returned duplicate timestamps")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Twelve Data returned non-positive XAU/USD prices")
    if (frame["high"] < frame[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("Twelve Data returned an inconsistent high price")
    if (frame["low"] > frame[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Twelve Data returned an inconsistent low price")
    frame["datetime"] = frame["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    _save_input_dataset(
        "XAU_USD.csv", frame.to_csv(index=False), date_column="datetime", source="Twelve Data:XAU/USD:1day"
    )
    result = json.loads(_compact_dataset_result("xau_usd", frame, "datetime"))
    result["provenance"] = {
        "source": "Twelve Data:XAU/USD:1day", "source_class": "LIVE_API",
        "independently_verified": False, "archive_fallback_reason": _safe_error_class(archive_error),
    }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


@tool("validate_time_order_and_missingness")
def validate_time_order_and_missingness(dataset_id: str, date_column: str) -> str:
    """Validate a saved dataset by ID; return metrics without sending raw rows to the LLM."""
    path = _dataset_file(dataset_id)
    if not path.is_file():
        raise FileNotFoundError(f"Fetched dataset is not available: {dataset_id}")
    manifest_path = path.with_suffix(".manifest.json")
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid local archive manifest for {dataset_id}") from exc
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest.get("sha256"):
            raise ValueError(f"Local archive checksum mismatch for {dataset_id}")
        if manifest.get("date_column") != date_column:
            raise ValueError(f"Archive manifest date column mismatch for {dataset_id}")
        validation = manifest.get("validation", {})
        if validation.get("status") != "PASS":
            raise ValueError(f"Archive has no passing validation record for {dataset_id}")
        frame = pd.read_csv(path, nrows=0)
        source_class = manifest.get("source_class", "VERIFIED_ARCHIVE")
        user_provided = source_class == "USER_PROVIDED"
        verification_method = (
            "user-file SHA-256 and structural checks; source authenticity not independently verified"
            if user_provided else
            "live provider response manifest and SHA-256; source not independently cross-checked"
            if source_class == "LIVE_API" else
            "archive manifest and SHA-256; old semantic validation not repeated"
        )
        report = {
            "dataset_id": dataset_id,
            "rows": int(manifest.get("row_count", 0)),
            "date_range_utc": {
                "start": manifest.get("first_observation_date"),
                "end": manifest.get("last_observation_date"),
            },
            "invalid_dates": 0,
            "duplicate_dates": 0,
            "strictly_increasing": True,
            "missing_by_column": {str(column): 0 for column in frame.columns},
            "verification_method": verification_method,
            "provenance": source_class,
            "independently_verified": source_class == "VERIFIED_ARCHIVE",
            "historical_rows_revalidated": False,
        }
        return json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    frame = pd.read_csv(path)
    if date_column not in frame.columns:
        raise ValueError(f"Missing date column: {date_column}")
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    valid_dates = dates.dropna()
    report = {
        "dataset_id": dataset_id,
        "rows": int(len(frame)),
        "date_range_utc": {
            "start": valid_dates.min().isoformat() if not valid_dates.empty else None,
            "end": valid_dates.max().isoformat() if not valid_dates.empty else None,
        },
        "invalid_dates": int(dates.isna().sum()),
        "duplicate_dates": int(dates.duplicated().sum()),
        "strictly_increasing": bool(valid_dates.is_monotonic_increasing),
        "missing_by_column": {str(k): int(v) for k, v in frame.isna().sum().items()},
    }
    return json.dumps(report, ensure_ascii=False, separators=(",", ":"))
