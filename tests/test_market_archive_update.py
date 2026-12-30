from __future__ import annotations

import os
import unittest
from datetime import date
from unittest.mock import patch

from scripts.update_market_archive import (
    ProviderDataError,
    _fred_rows,
    _require_env,
    _twelve_data_collect,
    _twelve_data_rows,
    update,
    _validate_rows,
)


def _candles(*days, bad=False):
    return [
        {"datetime": d, "open": "2650", "high": "2640" if bad else "2660", "low": "2640", "close": "2655"}
        for d in days
    ]


class _Ok:
    status_code = 200

    def __init__(self, values):
        self._values = values

    def json(self):
        return {"status": "ok", "values": self._values}


class MarketArchiveUpdateTests(unittest.TestCase):
    def test_archive_access_failure_stops_before_provider_fetch(self):
        config = {
            "FRED_API_KEY": "fred-test",
            "TWELVE_DATA_API_KEY": "twelve-test",
            "ARCHIVE_STORE_GITHUB_TOKEN": "archive-test",
            "ARCHIVE_STORE_GITHUB_REPO": "owner/archive",
        }
        with patch.dict(os.environ, config), patch(
            "scripts.update_market_archive.archive_access_check",
            return_value={"ok": False, "reason": "NO_REPO_ACCESS"},
        ), patch("scripts.update_market_archive._fred_rows") as fetch:
            with self.assertRaisesRegex(RuntimeError, "NO_REPO_ACCESS"):
                update("update", end_date=date(2026, 12, 17))
        fetch.assert_not_called()

    def test_new_rows_are_sorted_and_daily_dates_normalized(self):
        rows = _validate_rows(
            [
                {"datetime": "2025-01-03 17:00:00", "open": "2650", "close": "2651"},
                {"datetime": "2025-01-02", "open": "2640", "close": "2641"},
            ],
            "datetime",
            "test-provider",
        )
        self.assertEqual(["2025-01-02", "2025-01-03"], [row["datetime"] for row in rows])

    def test_duplicate_dates_fail(self):
        with self.assertRaisesRegex(ProviderDataError, "duplicate observation date"):
            _validate_rows(
                [
                    {"date": "2025-01-02", "value": "1.2"},
                    {"date": "2025-01-02", "value": "1.3"},
                ],
                "date",
                "test-provider",
            )

    def test_non_numeric_or_non_finite_market_values_fail(self):
        for value in ("not-number", "NaN", "Infinity"):
            with self.subTest(value=value), self.assertRaises(ProviderDataError):
                _validate_rows([{"date": "2025-01-02", "value": value}], "date", "test-provider")

    def test_missing_configuration_fails_before_any_fetch(self):
        keys = ("FRED_API_KEY", "TWELVE_DATA_API_KEY", "AUDIT_STORE_GITHUB_TOKEN", "AUDIT_STORE_GITHUB_REPO")
        old = {key: os.environ.get(key) for key in keys}
        try:
            for key in keys:
                os.environ.pop(key, None)
            with self.assertRaisesRegex(RuntimeError, "FRED_API_KEY"):
                _require_env(*keys)
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_twelve_data_date_range_omits_outputsize_and_parses_provider_error(self):
        class Response:
            status_code = 400

            @staticmethod
            def json():
                return {"code": 400, "message": "Invalid range"}

        with patch("scripts.update_market_archive.requests.get", return_value=Response()) as get:
            with self.assertRaisesRegex(ProviderDataError, r"HTTP 400 \(code 400: Invalid range\)"):
                _twelve_data_rows(date(2026, 12, 17), date(2026, 12, 17), "test-secret")

        params = get.call_args.kwargs["params"]
        self.assertEqual("2026-12-17", params["start_date"])
        self.assertEqual("2026-12-17", params["end_date"])
        self.assertNotIn("outputsize", params)

    def test_twelve_data_error_redacts_api_key(self):
        class Response:
            status_code = 400

            @staticmethod
            def json():
                return {"code": 400, "message": "Rejected test-secret"}

        with patch("scripts.update_market_archive.requests.get", return_value=Response()):
            with self.assertRaises(ProviderDataError) as raised:
                _twelve_data_rows(date(2026, 12, 17), date(2026, 12, 17), "test-secret")
        self.assertNotIn("test-secret", str(raised.exception))
        self.assertIn("[REDACTED]", str(raised.exception))


class TwelveDataCollectTests(unittest.TestCase):
    def test_same_day_catch_up_uses_outputsize_not_a_date_window(self):
        values = _candles("2026-12-16", "2026-12-15", "2026-12-14")
        with patch("scripts.update_market_archive.requests.get", return_value=_Ok(values)) as get:
            rows = _twelve_data_collect(date(2026, 12, 16), date(2026, 12, 17), "k")
        params = get.call_args.kwargs["params"]
        self.assertIn("outputsize", params)
        self.assertNotIn("start_date", params)
        self.assertEqual(["2026-12-16"], [r["datetime"] for r in rows])

    def test_todays_forming_candle_is_never_archived(self):
        values = _candles("2026-12-17", "2026-12-16")
        with patch("scripts.update_market_archive.requests.get", return_value=_Ok(values)):
            rows = _twelve_data_collect(date(2026, 12, 16), date(2026, 12, 17), "k")
        self.assertEqual(["2026-12-16"], [r["datetime"] for r in rows])

    def test_nothing_to_fetch_when_cursor_is_today(self):
        with patch("scripts.update_market_archive.requests.get") as get:
            rows = _twelve_data_collect(date(2026, 12, 17), date(2026, 12, 17), "k")
        self.assertEqual([], rows)
        get.assert_not_called()

    def test_bootstrap_is_split_into_windows_below_row_cap(self):
        with patch("scripts.update_market_archive.requests.get", return_value=_Ok(_candles("2008-01-02"))) as get:
            _twelve_data_collect(date(2008, 1, 1), date(2026, 12, 17), "k")
        self.assertGreater(get.call_count, 15)
        for call in get.call_args_list:
            p = call.kwargs["params"]
            span = (date.fromisoformat(p["end_date"]) - date.fromisoformat(p["start_date"])).days
            self.assertLessEqual(span, 365)

    def test_row_cap_is_refused_instead_of_truncating_history(self):
        values = [{"datetime": f"{2000 + i // 366}-01-01", "open": "1", "high": "1", "low": "1", "close": "1"} for i in range(5000)]
        with patch("scripts.update_market_archive.requests.get", return_value=_Ok(values)):
            with self.assertRaisesRegex(ProviderDataError, "row cap"):
                _twelve_data_rows(date(2008, 1, 1), date(2026, 12, 17), "k")

    def test_impossible_candle_is_rejected(self):
        with patch("scripts.update_market_archive.requests.get", return_value=_Ok(_candles("2026-12-16", bad=True))):
            with self.assertRaisesRegex(ProviderDataError, "inconsistent OHLC"):
                _twelve_data_rows(None, None, "k", outputsize=10)


    def test_impossible_candle_error_names_the_actual_symbol(self):
        with patch("scripts.update_market_archive.requests.get", return_value=_Ok(_candles("2026-12-16", bad=True))):
            with self.assertRaisesRegex(ProviderDataError, "USD/JPY"):
                _twelve_data_rows(None, None, "k", outputsize=10, symbol="USD/JPY")


class RetryTests(unittest.TestCase):
    class _Resp:
        def __init__(self, code, payload=None):
            self.status_code = code
            self._payload = payload or {}

        def json(self):
            return self._payload

    def test_fred_transient_500_is_retried_then_succeeds(self):
        ok = self._Resp(200, {"observations": [{"date": "2026-12-16", "value": "4.1"}]})
        with patch("scripts.update_market_archive.time.sleep") as sleep, patch(
            "scripts.update_market_archive.requests.get",
            side_effect=[self._Resp(500), self._Resp(500), ok],
        ) as get:
            rows = _fred_rows("DGS10", date(2026, 12, 16), date(2026, 12, 17), "k")
        self.assertEqual(3, get.call_count)
        self.assertEqual(2, sleep.call_count)
        self.assertEqual("2026-12-16", rows[0]["date"])

    def test_persistent_500_fails_after_bounded_retries(self):
        with patch("scripts.update_market_archive.time.sleep"), patch(
            "scripts.update_market_archive.requests.get", return_value=self._Resp(500)
        ) as get:
            with self.assertRaisesRegex(ProviderDataError, "HTTP 500"):
                _fred_rows("DGS10", date(2026, 12, 16), date(2026, 12, 17), "k")
        self.assertEqual(4, get.call_count)

    def test_client_errors_are_not_retried(self):
        with patch("scripts.update_market_archive.time.sleep") as sleep, patch(
            "scripts.update_market_archive.requests.get", return_value=self._Resp(400)
        ) as get:
            with self.assertRaisesRegex(ProviderDataError, "HTTP 400"):
                _fred_rows("DGS10", date(2026, 12, 16), date(2026, 12, 17), "k")
        self.assertEqual(1, get.call_count)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
