from __future__ import annotations

import os
import unittest
from datetime import date
from unittest.mock import patch

from scripts.update_market_archive import (
    ProviderDataError,
    _require_env,
    _twelve_data_rows,
    _validate_rows,
)


class MarketArchiveUpdateTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
