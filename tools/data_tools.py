"""External data tools. They fail closed when credentials or data are unavailable."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from crewai.tools import tool


def _save_input_dataset(name: str, csv_text: str) -> None:
    """Persist fetched research input for deterministic downstream backtests."""
    directory = Path(os.getenv("ARTIFACT_INPUT_DIR", "artifacts/input_data"))
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(csv_text, encoding="utf-8")


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@tool("fetch_fred_series")
def fetch_fred_series(series_id: str, start_date: str, end_date: str) -> str:
    """Fetch one FRED series as CSV text. Requires FRED_API_KEY."""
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
    return frame.to_csv(index=False)


@tool("fetch_twelve_data_time_series")
def fetch_twelve_data_time_series(symbol: str, interval: str, start_date: str, end_date: str) -> str:
    """Fetch Twelve Data time series as CSV text. Requires TWELVE_DATA_API_KEY."""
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
    csv_text = frame.to_csv(index=False)
    _save_input_dataset("XAU_USD.csv", csv_text)
    return csv_text


@tool("validate_time_order_and_missingness")
def validate_time_order_and_missingness(csv_text: str, date_column: str) -> str:
    """Validate chronological order and report missingness; never fills values."""
    from io import StringIO

    frame = pd.read_csv(StringIO(csv_text))
    if date_column not in frame.columns:
        raise ValueError(f"Missing date column: {date_column}")
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    report = {
        "rows": int(len(frame)),
        "invalid_dates": int(dates.isna().sum()),
        "duplicate_dates": int(dates.duplicated().sum()),
        "strictly_increasing": bool(dates.dropna().is_monotonic_increasing),
        "missing_by_column": frame.isna().sum().to_dict(),
    }
    return str(report)
