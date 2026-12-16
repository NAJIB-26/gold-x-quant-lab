"""External data tools. They fail closed when credentials or data are unavailable."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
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


def _compact_dataset_result(dataset_id: str, frame: pd.DataFrame, date_column: str) -> str:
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
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@tool("fetch_fred_series")
def fetch_fred_series(series_id: str, start_date: str, end_date: str) -> str:
    """Fetch one FRED series, save its CSV, and return a compact dataset manifest."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", series_id):
        raise ValueError("Invalid FRED series_id")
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
    """Fetch Twelve Data, save its CSV, and return a compact dataset manifest."""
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
