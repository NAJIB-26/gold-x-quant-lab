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
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_store import (
    append_verified_market_series,
    archive_access_check,
    read_verified_market_series,
)


BOOTSTRAP_START = date(2008, 1, 1)
FRED_SERIES = ("DFII10", "DGS10", "DGS2", "T10YIE")
TWELVE_SERIES_ID = "XAU_USD"
TWELVE_SYMBOL = "XAU/USD"
REQUEST_TIMEOUT_SECONDS = 45


RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_DELAYS_SECONDS = (3, 10, 30)


def _get(url: str, *, params: dict[str, Any], timeout: int) -> requests.Response:
    """GET with bounded retries for transient provider failures (5xx, 429, network).

    4xx responses other than 429 are real request errors and are returned at once.
    Retries sleep 3/10/30 s, so a stuck provider fails the run after ~45 s of waiting.
    """
    attempts = len(RETRY_DELAYS_SECONDS) + 1
    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException:
            if last:
                raise
        else:
            if response.status_code not in RETRY_STATUS or last:
                return response
        time.sleep(RETRY_DELAYS_SECONDS[attempt])
    raise AssertionError("unreachable")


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
        response = _get(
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


TWELVE_MAX_ROWS = 5000
TWELVE_RECENT_BARS = 60
TWELVE_CHUNK_DAYS = 365


TWELVE_PAUSE_SECONDS = 0.0  # extras job raises this to respect the free plan's per-minute credits


def _twelve_params(start: date | None, end: date | None, api_key: str, outputsize: int | None,
                   symbol: str = TWELVE_SYMBOL) -> dict[str, Any]:
    params: dict[str, Any] = {"symbol": symbol, "interval": "1day", "format": "JSON", "apikey": api_key}
    if outputsize is not None:
        params["outputsize"] = outputsize  # recent bars; no date window
    else:
        params["start_date"] = start.isoformat()
        params["end_date"] = end.isoformat()
    return params


def _check_ohlc(row: dict[str, str], symbol: str = "XAU/USD") -> None:
    """Reject physically impossible candles: the archive is append-only."""
    try:
        o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
    except (KeyError, ValueError):
        return
    if h < max(o, c, l) or l > min(o, c, h) or min(o, h, l, c) <= 0:
        raise ProviderDataError(f"Twelve Data:{symbol}: inconsistent OHLC in candle {row.get('datetime')}")


def _twelve_data_rows(
    start: date | None, end: date | None, api_key: str, *, outputsize: int | None = None,
    symbol: str = TWELVE_SYMBOL,
) -> list[dict[str, str]]:
    if TWELVE_PAUSE_SECONDS:
        time.sleep(TWELVE_PAUSE_SECONDS)
    try:
        response = _get(
            "https://api.twelvedata.com/time_series",
            params=_twelve_params(start, end, api_key, outputsize, symbol),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise ProviderDataError(f"Twelve Data {symbol} request failed ({exc.__class__.__name__})") from exc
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
            f"Twelve Data {symbol} request failed with HTTP {response.status_code}{detail}"
        )
    try:
        payload: dict[str, Any] = response.json()
    except ValueError as exc:
        raise ProviderDataError(f"Twelve Data {symbol} returned invalid JSON") from exc
    if payload.get("status") == "error" or payload.get("code", 200) not in (200, "200"):
        raise ProviderDataError(
            f"Twelve Data {symbol} rejected the request (code {payload.get('code', 'unknown')}: "
            f"{' '.join(str(payload.get('message', '')).replace(api_key, '[REDACTED]').split())[:200]})"
        )
    values = payload.get("values", [])
    rows: list[dict[str, str]] = []
    for item in values:
        if not isinstance(item, dict):
            raise ProviderDataError("Twelve Data returned a malformed candle")
        rows.append({str(k): str(v).strip() for k, v in item.items()})
    if len(rows) >= TWELVE_MAX_ROWS:
        # The provider silently drops the oldest bars at its cap; never archive a truncated window.
        raise ProviderDataError(f"Twelve Data {symbol} response hit the row cap; request a smaller window")
    validated = _validate_rows(rows, "datetime", f"Twelve Data:{symbol}")
    for row in validated:
        _check_ohlc(row, symbol)
    return validated


def _twelve_data_collect(start: date, today: date, api_key: str, symbol: str = TWELVE_SYMBOL) -> list[dict[str, str]]:
    """Complete daily candles from ``start`` through yesterday (UTC).

    Today's candle is still forming and the archive is immutable, so it is never fetched
    or kept. Short catch-ups use ``outputsize`` (a same-day or one-day date window is
    rejected by the provider); long bootstraps use year-sized windows below the row cap.
    """
    last_complete = today - timedelta(days=1)
    if start > last_complete:
        return []
    if (last_complete - start).days < TWELVE_RECENT_BARS // 2:
        recent = _twelve_data_rows(None, None, api_key, outputsize=TWELVE_RECENT_BARS, symbol=symbol)
        return [r for r in recent if start.isoformat() <= r["datetime"] <= last_complete.isoformat()]
    rows: list[dict[str, str]] = []
    cursor = start
    while cursor <= last_complete:
        window_end = min(cursor + timedelta(days=TWELVE_CHUNK_DAYS - 1), last_complete)
        if window_end > cursor:
            rows.extend(_twelve_data_rows(cursor, window_end, api_key, symbol=symbol))
        cursor = window_end + timedelta(days=1)
    by_date = {r["datetime"]: r for r in rows}
    return [by_date[d] for d in sorted(by_date) if d <= last_complete.isoformat()]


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
    _require_env("FRED_API_KEY", "TWELVE_DATA_API_KEY")
    missing_archive = []
    if not (os.getenv("ARCHIVE_STORE_GITHUB_TOKEN", "").strip() or os.getenv("AUDIT_STORE_GITHUB_TOKEN", "").strip()):
        missing_archive.append("ARCHIVE_STORE_GITHUB_TOKEN (or AUDIT_STORE_GITHUB_TOKEN)")
    if not (os.getenv("ARCHIVE_STORE_GITHUB_REPO", "").strip() or os.getenv("AUDIT_STORE_GITHUB_REPO", "").strip()):
        missing_archive.append("ARCHIVE_STORE_GITHUB_REPO (or AUDIT_STORE_GITHUB_REPO)")
    if missing_archive:
        raise RuntimeError("Missing required configuration: " + ", ".join(missing_archive))
    archive_check = archive_access_check()
    if archive_check.get("reason") not in {"OK", "ARCHIVE_EMPTY"}:
        reason = archive_check.get("reason", "UNKNOWN")
        raise RuntimeError(
            "Private archive access preflight failed "
            f"({reason}); verify the archive token can read the configured repository"
        )
    end = end_date or datetime.now(timezone.utc).date()
    if end < BOOTSTRAP_START:
        raise ValueError("end date precedes the configured archive start")

    # Phase 1: fetch every series before committing any, so a late provider failure
    # cannot leave the archive with series that end on different dates.
    fetched: dict[str, tuple[list[dict[str, str]], str, str]] = {}
    results: dict[str, Any] = {}
    for series_id in FRED_SERIES:
        start = _cursor(series_id, bootstrap=(mode == "bootstrap"))
        if start > end:
            results[series_id] = {"status": "NO_NEW_DATA", "appended_rows": 0}
            continue
        rows = _fred_rows(series_id, start, end, os.environ["FRED_API_KEY"].strip())
        fetched[series_id] = (rows, f"FRED:{series_id}", "date")

    start = _cursor(TWELVE_SERIES_ID, bootstrap=(mode == "bootstrap"))
    gold_rows = _twelve_data_collect(start, end, os.environ["TWELVE_DATA_API_KEY"].strip())
    if gold_rows:
        fetched[TWELVE_SERIES_ID] = (gold_rows, f"Twelve Data:{TWELVE_SYMBOL}:1day", "datetime")
    else:
        last_complete = end - timedelta(days=1)
        results[TWELVE_SERIES_ID] = {
            "status": "NO_NEW_DATA", "appended_rows": 0,
            "note": (f"latest complete UTC candle is {last_complete.isoformat()}; today's candle "
                     "closes at 00:00 UTC and the archive never stores a forming candle"),
        }

    # Phase 2: append.
    for series_id, (rows, source, date_column) in fetched.items():
        results[series_id] = append_verified_market_series(
            series_id, rows, source=source, date_column=date_column
        )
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
            + (f" ({result['note']})" if result.get("note") else "")
        )
    print(f"ARCHIVE_UPDATE_COMPLETE: mode={args.mode} series={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
