"""External data tools. They fail closed when credentials or data are unavailable."""
from __future__ import annotations

import json
import hashlib
import os
import re
from pathlib import Path
from io import StringIO
from typing import Any

import pandas as pd
import requests
from crewai.tools import tool


def _input_dir() -> Path:
    return Path(os.getenv("ARTIFACT_INPUT_DIR", "artifacts/input_data"))


def _save_input_dataset(name: str, csv_text: str) -> None:
    """Persist fetched research input for deterministic downstream backtests."""
    if Path(name).name != name or not name.endswith(".csv"):
        raise ValueError("Dataset filename must be a plain CSV filename")
    directory = _input_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(csv_text, encoding="utf-8")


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
    if _archive_mode_enabled():
        return _load_archived_dataset(f"fred_{series_id}", series_id, "date")
    api_key = _required_env("FRED_API_KEY")
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start_date,
        "observation_end": end_date,
    }
    response = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    observations = payload.get("observations", [])
    if not observations:
        raise ValueError(f"No observations returned for FRED series {series_id}")
    frame = pd.DataFrame(observations)[["date", "value"]]
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"])
    if frame.empty:
        raise ValueError(f"FRED series {series_id} contained no numeric observations")
    dataset_id = f"fred_{series_id}"
    _save_input_dataset(f"{series_id}.csv", frame.to_csv(index=False))
    return _compact_dataset_result(dataset_id, frame, "date")


@tool("fetch_twelve_data_time_series")
def fetch_twelve_data_time_series(symbol: str, interval: str, start_date: str, end_date: str) -> str:
    """Load the verified XAU/USD daily series from the durable archive by default."""
    if _archive_mode_enabled():
        if symbol.upper().replace(" ", "") not in {"XAU/USD", "XAUUSD"} or interval != "1day":
            raise ValueError("Verified archive contains only XAU/USD at 1day interval")
        return _load_archived_dataset("xau_usd", "XAU_USD", "datetime")
    api_key = _required_env("TWELVE_DATA_API_KEY")
    params = {
        "symbol": symbol,
        "interval": interval,
        "start_date": start_date,
        "end_date": end_date,
        "apikey": api_key,
        "format": "JSON",
    }
    response = requests.get(
        "https://api.twelvedata.com/time_series",
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    if payload.get("status") == "error":
        raise RuntimeError(payload.get("message", "Twelve Data request failed"))
    values = payload.get("values", [])
    if not values:
        raise ValueError(f"No observations returned for Twelve Data symbol {symbol}")
    frame = pd.DataFrame(values)
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["datetime"]).sort_values("datetime")
    if frame.empty:
        raise ValueError(f"No valid timestamps returned for Twelve Data symbol {symbol}")
    _save_input_dataset("XAU_USD.csv", frame.to_csv(index=False))
    return _compact_dataset_result("xau_usd", frame, "datetime")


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
            "verification_method": "archive manifest and SHA-256; old semantic validation not repeated",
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
