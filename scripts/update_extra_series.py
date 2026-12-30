#!/usr/bin/env python3
"""Optional extra market series for research (dollar, VIX, FX/silver, CFTC gold positioning).

Separate from the core archive job on purpose: a series the provider plan does not support, or a
provider outage, is recorded as SKIPPED and never blocks or corrupts the verified core archive
(XAU_USD, DFII10, DGS10, DGS2, T10YIE). Data only; no LLM and no trading logic.
"""
from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import update_market_archive as core
from audit_store import append_verified_market_series, archive_access_check, read_verified_market_series

EXTRA_FRED = {
    "DTWEXBGS": "Nominal broad US dollar index", "VIXCLS": "VIX close",
    "DFEDTARU": "Fed funds target range, upper limit", "DFEDTARL": "Fed funds target range, lower limit",
    "DEXJPUS": "JPY per USD (FRED H.10; replaces USD/JPY, which the free Twelve Data plan lacks)",
}
NOWCAST_SERIES_ID = "CLEVELAND_NOWCAST"
NOWCAST_URL = "https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting"
EXTRA_TWELVE = {"EUR_USD": "EUR/USD", "XAG_USD": "XAG/USD", "USD_JPY": "USD/JPY"}
CFTC_SERIES_ID = "CFTC_GOLD_COT"
CFTC_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"  # Disaggregated, futures only
CFTC_GOLD_CODE = "088691"  # GOLD - COMMODITY EXCHANGE INC.
TWELVE_PAUSE_SECONDS = 8.0  # free plan: 8 API credits per minute


def _start_for(series_id: str) -> date:
    try:
        _, manifest = read_verified_market_series(series_id)
    except FileNotFoundError:
        return core.BOOTSTRAP_START
    last = manifest.get("last_observation_date")
    return date.fromisoformat(last) + timedelta(days=1) if isinstance(last, str) else core.BOOTSTRAP_START


def cftc_rows(start: date, end: date) -> list[dict[str, str]]:
    """Managed-money long/short and open interest for COMEX gold, keyed by the report (as-of) date.

    Positions are as of Tuesday and published the following Friday: consumers must lag them
    (see research_features.COT_RELEASE_LAG_DAYS) before using them point-in-time.
    """
    params = {
        "$select": "report_date_as_yyyy_mm_dd,m_money_positions_long_all,m_money_positions_short_all,open_interest_all",
        "$where": (f"cftc_contract_market_code='{CFTC_GOLD_CODE}' AND "
                   f"report_date_as_yyyy_mm_dd >= '{start.isoformat()}T00:00:00.000' AND "
                   f"report_date_as_yyyy_mm_dd <= '{end.isoformat()}T23:59:59.000'"),
        "$order": "report_date_as_yyyy_mm_dd", "$limit": 50000,
    }
    try:
        response = core._get(CFTC_URL, params=params, timeout=core.REQUEST_TIMEOUT_SECONDS)
    except core.requests.RequestException as exc:
        raise core.ProviderDataError(f"CFTC request failed ({exc.__class__.__name__})") from exc
    if response.status_code != 200:
        raise core.ProviderDataError(f"CFTC request failed with HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise core.ProviderDataError("CFTC returned invalid JSON") from exc
    if not isinstance(payload, list):
        raise core.ProviderDataError("CFTC returned an unexpected payload")
    rows = []
    for item in payload:
        try:
            rows.append({
                "date": str(item["report_date_as_yyyy_mm_dd"])[:10],
                "mm_long": str(int(float(item["m_money_positions_long_all"]))),
                "mm_short": str(int(float(item["m_money_positions_short_all"]))),
                "open_interest": str(int(float(item["open_interest_all"]))),
            })
        except (KeyError, ValueError, TypeError) as exc:
            raise core.ProviderDataError("CFTC record is missing an expected field") from exc
    return core._validate_rows(rows, "date", "CFTC:gold_cot")


def nowcast_rows(today: date) -> list[dict[str, str]]:
    """Today's Cleveland Fed nowcast snapshot (point-in-time record; the page has no history file)."""
    from inflation_nowcast import NowcastParseError, parse_nowcast_snapshot

    try:
        response = core.requests.get(NOWCAST_URL, timeout=core.REQUEST_TIMEOUT_SECONDS,
                                     headers={"User-Agent": "gold-x-quant-lab research snapshot"})
    except core.requests.RequestException as exc:
        raise core.ProviderDataError(f"Cleveland Fed request failed ({exc.__class__.__name__})") from exc
    if response.status_code != 200:
        raise core.ProviderDataError(f"Cleveland Fed request failed with HTTP {response.status_code}")
    try:
        return [parse_nowcast_snapshot(response.text, today)]
    except NowcastParseError as exc:
        raise core.ProviderDataError(f"Cleveland Fed page layout not recognised: {exc}") from exc


def update_extras(end_date: date | None = None) -> dict[str, Any]:
    core._require_env("FRED_API_KEY", "TWELVE_DATA_API_KEY")
    check = archive_access_check()
    if check.get("reason") not in {"OK", "ARCHIVE_EMPTY"}:
        raise RuntimeError(f"Private archive access preflight failed ({check.get('reason', 'UNKNOWN')})")
    end = end_date or datetime.now(timezone.utc).date()
    core.TWELVE_PAUSE_SECONDS = TWELVE_PAUSE_SECONDS
    results: dict[str, Any] = {}

    def run(series_id: str, fetch, source: str, date_column: str) -> None:
        try:
            start = _start_for(series_id)
            if start > end:
                results[series_id] = {"status": "NO_NEW_DATA", "appended_rows": 0}
                return
            rows = fetch(start)
            if not rows:
                results[series_id] = {"status": "NO_NEW_DATA", "appended_rows": 0}
                return
            results[series_id] = append_verified_market_series(series_id, rows, source=source, date_column=date_column)
        except Exception as exc:  # one failing optional series must never stop the others
            reason = " ".join(str(exc).split())[:240]
            for secret in (os.getenv("FRED_API_KEY", ""), os.getenv("TWELVE_DATA_API_KEY", "")):
                if secret:
                    reason = reason.replace(secret, "[REDACTED]")
            results[series_id] = {"status": "SKIPPED", "reason": f"{exc.__class__.__name__}: {reason}"}

    fred_key = os.environ["FRED_API_KEY"].strip()
    for series_id in EXTRA_FRED:
        run(series_id, lambda start, sid=series_id: core._fred_rows(sid, start, end, fred_key), f"FRED:{series_id}", "date")
    run(CFTC_SERIES_ID, lambda start: cftc_rows(start, end), "CFTC:disaggregated_futures_only:088691", "date")
    run(NOWCAST_SERIES_ID, lambda start: nowcast_rows(end) if start <= end else [],
        "Cleveland Fed:inflation-nowcasting (daily snapshot)", "date")
    twelve_key = os.environ["TWELVE_DATA_API_KEY"].strip()
    for series_id, symbol in EXTRA_TWELVE.items():
        run(series_id, lambda start, sym=symbol: core._twelve_data_collect(start, end, twelve_key, sym),
            f"Twelve Data:{symbol}:1day", "datetime")
    return results


def main() -> int:
    try:
        results = update_extras()
    except Exception as exc:
        print(f"EXTRA_UPDATE_FAILED: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        return 1
    for series_id, result in results.items():
        if result.get("status") == "SKIPPED":
            print(f"{series_id}: SKIPPED {result['reason']}")
        else:
            print(f"{series_id}: {result.get('status')} appended={result.get('appended_rows', 0)} "
                  f"last_date={result.get('last_observation_date', 'unchanged')}")
    skipped = sum(1 for r in results.values() if r.get("status") == "SKIPPED")
    print(f"EXTRA_UPDATE_COMPLETE: series={len(results)} skipped={skipped}")
    return 0  # skipped optional series are reported, never fatal


if __name__ == "__main__":
    raise SystemExit(main())
