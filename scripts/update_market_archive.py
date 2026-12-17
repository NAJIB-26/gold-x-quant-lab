#!/usr/bin/env python3
"""Bootstrap or incrementally refresh verified market-data archives.

This script is intended for a dedicated scheduled GitHub Actions workflow. It
uses provider APIs only here; CrewAI runs read the resulting private archive.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_store import append_verified_market_series, read_verified_market_series


BOOTSTRAP_START = date(2008, 1, 1)
FRED_SERIES = ("DFII10", "DGS10", "DGS2", "T10YIE")
TWELVE_SERIES_ID = "XAU_USD"
TWELVE_SYMBOL = "XAU/USD"
REQUEST_TIMEOUT_SECONDS = 45


class ProviderDataError(RuntimeError):
    """A provider returned a response that cannot be safely archived."""


def _require_env(*names: str) -> None:
    missing = [name for name in names if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError("Missing required configuration: " + ", ".join(missing))


def _validate_rows(rows: list[dict[str, str]], date_column: str, label: str) -> list[dict[str, str]]:
    """Validate only the newly fetched provider response; do not rewrite old rows."""
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        if date_column not in row:
            raise ProviderDataError(f"{label}: response missing date field {date_column}")
        raw_date = str(row[date_column]).strip()
        try:
            if len(raw_date) == 10:
                obs_date = date.fromisoformat(raw_date)
            else:
                timestamp = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                obs_date = timestamp.date()
        except ValueError as exc:
            raise ProviderDataError(f"{label}: invalid observation date") from exc
        day = obs_date.isoformat()
        if day in seen:
            raise ProviderDataError(f"{label}: duplicate observation date {day}")
        seen.add(day)
        clean = {str(k): str(v).strip() for k, v in row.items()}
        clean[date_column] = day
        if any(not value for value in clean.values()):
            raise ProviderDataError(f"{label}: missing field in new observation {day}")
        for field, value in clean.items():
            if field == date_column:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ProviderDataError(f"{label}: non-numeric {field} in new observation {day}") from exc
            if not math.isfinite(number):
                raise ProviderDataError(f"{label}: non-finite {field} in new observation {day}")
        normalized.append(clean)
    normalized.sort(key=lambda item: item[date_column])
    return normalized


def _fred_rows(series_id: str, start: date, end: date, api_key: str) -> list[dict[str, str]]:
    try:
        response = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start.isoformat(),
                "observation_end": end.isoformat(),
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise ProviderDataError(f"FRED {series_id} request failed ({exc.__class__.__name__})") from exc
    if response.status_code != 200:
        raise ProviderDataError(f"FRED {series_id} request failed with HTTP {response.status_code}")
    try:
        payload: dict[str, Any] = response.json()
    except ValueError as exc:
        raise ProviderDataError(f"FRED {series_id} returned invalid JSON") from exc
    if "error_code" in payload:
        raise ProviderDataError(f"FRED {series_id} rejected the request (code {payload.get('error_code')})")
    rows = []
    for observation in payload.get("observations", []):
        value = str(observation.get("value", "")).strip()
        # FRED uses '.' for periods with no published observation.
        if not value or value == ".":
            continue
        rows.append({"date": str(observation.get("date", "")), "value": value})
    return _validate_rows(rows, "date", f"FRED:{series_id}")


def _twelve_data_rows(start: date, end: date, api_key: str) -> list[dict[str, str]]:
    try:
        response = requests.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": TWELVE_SYMBOL,
                "interval": "1day",
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "format": "JSON",
                "apikey": api_key,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise ProviderDataError(f"Twelve Data XAU/USD request failed ({exc.__class__.__name__})") from exc
    if response.status_code != 200:
        try:
            error_payload = response.json()
        except ValueError:
            error_payload = {}
        provider_code = error_payload.get("code", "unknown") if isinstance(error_payload, dict) else "unknown"
        provider_message = error_payload.get("message", "") if isinstance(error_payload, dict) else ""
        safe_message = " ".join(str(provider_message).replace(api_key, "[REDACTED]").split())[:300]
        detail = f" (code {provider_code}: {safe_message})" if safe_message else f" (code {provider_code})"
        raise ProviderDataError(
            f"Twelve Data XAU/USD request failed with HTTP {response.status_code}{detail}"
        )
    try:
        payload: dict[str, Any] = response.json()
    except ValueError as exc:
        raise ProviderDataError("Twelve Data XAU/USD returned invalid JSON") from exc
    if payload.get("status") == "error" or payload.get("code", 200) not in (200, "200"):
        raise ProviderDataError(f"Twelve Data XAU/USD rejected the request (code {payload.get('code', 'unknown')})")
    values = payload.get("values", [])
    rows: list[dict[str, str]] = []
    for item in values:
        if not isinstance(item, dict):
            raise ProviderDataError("Twelve Data returned a malformed candle")
        rows.append({str(k): str(v).strip() for k, v in item.items()})
    return _validate_rows(rows, "datetime", "Twelve Data:XAU/USD")


def _cursor(series_id: str, bootstrap: bool) -> date:
    try:
        _, manifest = read_verified_market_series(series_id)
    except FileNotFoundError:
        if not bootstrap:
            raise RuntimeError(
                f"Archive series {series_id} is missing; run once with --mode bootstrap"
            )
        return BOOTSTRAP_START
    last = manifest.get("last_observation_date")
    if not isinstance(last, str):
        raise RuntimeError(f"Archive manifest for {series_id} has no last observation date")
    try:
        return date.fromisoformat(last) + timedelta(days=1)
    except ValueError as exc:
        raise RuntimeError(f"Archive manifest for {series_id} has an invalid cursor") from exc


def update(mode: str, end_date: date | None = None) -> dict[str, Any]:
    """Refresh all configured series; requires five provider calls per full pass."""
    if mode not in {"bootstrap", "update"}:
        raise ValueError("mode must be bootstrap or update")
    _require_env(
        "FRED_API_KEY",
        "TWELVE_DATA_API_KEY",
        "AUDIT_STORE_GITHUB_TOKEN",
        "AUDIT_STORE_GITHUB_REPO",
    )
    end = end_date or datetime.now(timezone.utc).date()
    if end < BOOTSTRAP_START:
        raise ValueError("end date precedes the configured archive start")

    results: dict[str, Any] = {}
    for series_id in FRED_SERIES:
        start = _cursor(series_id, bootstrap=(mode == "bootstrap"))
        if start > end:
            results[series_id] = {"status": "NO_NEW_DATA", "appended_rows": 0}
            continue
        rows = _fred_rows(series_id, start, end, os.environ["FRED_API_KEY"].strip())
        results[series_id] = append_verified_market_series(
            series_id,
            rows,
            source=f"FRED:{series_id}",
            date_column="date",
        )

    start = _cursor(TWELVE_SERIES_ID, bootstrap=(mode == "bootstrap"))
    if start <= end:
        rows = _twelve_data_rows(start, end, os.environ["TWELVE_DATA_API_KEY"].strip())
        results[TWELVE_SERIES_ID] = append_verified_market_series(
            TWELVE_SERIES_ID,
            rows,
            source=f"Twelve Data:{TWELVE_SYMBOL}:1day",
            date_column="datetime",
        )
    else:
        results[TWELVE_SERIES_ID] = {"status": "NO_NEW_DATA", "appended_rows": 0}
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bootstrap", "update"), required=True)
    args = parser.parse_args()
    try:
        results = update(args.mode)
    except Exception as exc:
        # Do not include request URLs, which can contain provider credentials.
        print(f"ARCHIVE_UPDATE_FAILED: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return 1
    for series_id, result in results.items():
        print(
            f"{series_id}: {result.get('status')} "
            f"appended={result.get('appended_rows', 0)} "
            f"last_date={result.get('last_observation_date', 'unchanged')}"
        )
    print(f"ARCHIVE_UPDATE_COMPLETE: mode={args.mode} series={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
