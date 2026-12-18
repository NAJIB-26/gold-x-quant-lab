from __future__ import annotations

import json
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.data_tools import (
    fetch_fred_series,
    fetch_twelve_data_time_series,
    validate_time_order_and_missingness,
)
from tools.manual_data import save_manual_csv


class MockResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class DataToolsTests(unittest.TestCase):
    def test_fred_fetch_saves_full_csv_and_returns_compact_manifest(self):
        payload = {
            "observations": [
                {"date": "2025-01-02", "value": "3.9"},
                {"date": "2025-01-03", "value": "."},
                {"date": "2025-01-06", "value": "4.0"},
            ]
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {
                "ARTIFACT_INPUT_DIR": directory,
                "FRED_API_KEY": "test-key",
                "MARKET_DATA_ARCHIVE_MODE": "direct_api",
            }
        ), patch("tools.data_tools.requests.get", return_value=MockResponse(payload)):
            result = json.loads(fetch_fred_series.func("DFII10", "2025-01-01", "2025-01-31"))
            csv_path = Path(directory) / "DFII10.csv"
            self.assertTrue(csv_path.is_file())
            self.assertEqual(2, result["rows"])
            self.assertEqual("fred_DFII10", result["dataset_id"])
            self.assertNotIn("3.9", json.dumps(result))

            report = json.loads(validate_time_order_and_missingness.func("fred_DFII10", "date"))
            self.assertEqual(2, report["rows"])
            self.assertEqual(0, report["invalid_dates"])
            self.assertTrue(report["strictly_increasing"])
            self.assertEqual("2025-01-02T00:00:00+00:00", report["date_range_utc"]["start"])

    def test_twelve_data_fetch_saves_csv_and_returns_compact_manifest(self):
        payload = {
            "values": [
                {"datetime": "2025-01-03", "open": "2650.1", "high": "2652.0", "low": "2649.0", "close": "2651.2"},
                {"datetime": "2025-01-02", "open": "2640.0", "high": "2643.0", "low": "2639.0", "close": "2641.0"},
            ]
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {
                "ARTIFACT_INPUT_DIR": directory,
                "TWELVE_DATA_API_KEY": "test-key",
                "MARKET_DATA_ARCHIVE_MODE": "direct_api",
            }
        ), patch("tools.data_tools.requests.get", return_value=MockResponse(payload)):
            result = json.loads(
                fetch_twelve_data_time_series.func("XAU/USD", "1day", "2025-01-01", "2025-01-31")
            )
            self.assertEqual("xau_usd", result["dataset_id"])
            self.assertEqual(2, result["rows"])
            self.assertTrue((Path(directory) / "XAU_USD.csv").is_file())
            self.assertNotIn("2651.2", json.dumps(result))
            report = json.loads(validate_time_order_and_missingness.func("xau_usd", "datetime"))
            self.assertTrue(report["strictly_increasing"])

    def test_archive_mode_loads_verified_fred_without_provider_api_call(self):
        raw_csv = b"date,value\n2025-01-02,3.9\n2025-01-03,4.0\n"
        manifest = {
            "series_id": "DFII10",
            "source": "FRED:DFII10",
            "date_column": "date",
            "row_count": 2,
            "first_observation_date": "2025-01-02",
            "last_observation_date": "2025-01-03",
            "fetched_at_utc": "2025-01-04T00:00:00+00:00",
            "verified_at_utc": "2025-01-04T00:00:01+00:00",
            "sha256": hashlib.sha256(raw_csv).hexdigest(),
            "validation": {"status": "PASS"},
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"ARTIFACT_INPUT_DIR": directory, "MARKET_DATA_ARCHIVE_MODE": "verified_archive"},
        ), patch(
            "audit_store.read_verified_market_series", return_value=(raw_csv, manifest)
        ), patch("tools.data_tools.requests.get", side_effect=AssertionError("provider API must not be called")):
            result = json.loads(fetch_fred_series.func("DFII10", "2008-01-01", "2025-01-03"))
            self.assertTrue(result["archive"]["verified"])
            self.assertEqual("FRED:DFII10", result["archive"]["source"])
            self.assertEqual(raw_csv, (Path(directory) / "DFII10.csv").read_bytes())
            report = json.loads(validate_time_order_and_missingness.func("fred_DFII10", "date"))

        self.assertFalse(report["historical_rows_revalidated"])
        self.assertEqual(2, report["rows"])
        self.assertTrue(report["strictly_increasing"])

    def test_archive_mode_accepts_only_the_archived_daily_gold_series(self):
        raw_csv = b"datetime,open,close\n2025-01-02,2640.0,2641.0\n"
        manifest = {
            "series_id": "XAU_USD",
            "source": "Twelve Data:XAU/USD:1day",
            "date_column": "datetime",
            "row_count": 1,
            "first_observation_date": "2025-01-02",
            "last_observation_date": "2025-01-02",
            "fetched_at_utc": "2025-01-03T00:00:00+00:00",
            "verified_at_utc": "2025-01-03T00:00:01+00:00",
            "sha256": hashlib.sha256(raw_csv).hexdigest(),
            "validation": {"status": "PASS"},
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"ARTIFACT_INPUT_DIR": directory, "MARKET_DATA_ARCHIVE_MODE": "verified_archive"},
        ), patch(
            "audit_store.read_verified_market_series", return_value=(raw_csv, manifest)
        ), patch("tools.data_tools.requests.get", side_effect=AssertionError("provider API must not be called")):
            result = json.loads(
                fetch_twelve_data_time_series.func("XAU/USD", "1day", "2008-01-01", "2025-01-02")
            )
        self.assertTrue(result["archive"]["verified"])
        self.assertEqual("xau_usd", result["dataset_id"])

    def test_manual_dataset_is_used_after_archive_failure_without_live_api_call(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = str(Path(directory) / "input_data")
            with patch.dict(
                os.environ,
                {"ARTIFACT_INPUT_DIR": input_path, "MARKET_DATA_ARCHIVE_MODE": "verified_archive", "FRED_API_KEY": ""},
            ), patch("audit_store.read_verified_market_series", side_effect=RuntimeError("archive unavailable")), patch(
                "tools.data_tools.requests.get", side_effect=AssertionError("manual source must avoid live API")
            ):
                save_manual_csv("DFII10", "date,value\n2025-01-02,4.0\n", directory)
                result = json.loads(fetch_fred_series.func("DFII10", "2025-01-01", "2025-01-03"))
                self.assertEqual("USER_PROVIDED", result["provenance"]["source_class"])
                self.assertFalse(result["provenance"]["independently_verified"])
                report = json.loads(validate_time_order_and_missingness.func("fred_DFII10", "date"))
                self.assertEqual("USER_PROVIDED", report["provenance"])

    def test_missing_archive_uses_live_api_only_when_api_key_is_configured(self):
        payload = {"observations": [{"date": "2025-01-02", "value": "4.0"}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ,
            {"ARTIFACT_INPUT_DIR": directory, "MARKET_DATA_ARCHIVE_MODE": "verified_archive", "FRED_API_KEY": "test-key"},
        ), patch("audit_store.read_verified_market_series", side_effect=RuntimeError("archive unavailable")), patch(
            "tools.data_tools.requests.get", return_value=MockResponse(payload)
        ) as request:
            result = json.loads(fetch_fred_series.func("DFII10", "2025-01-01", "2025-01-03"))
            self.assertEqual("LIVE_API", result["provenance"]["source_class"])
            self.assertEqual(1, request.call_count)
            report = json.loads(validate_time_order_and_missingness.func("fred_DFII10", "date"))
            self.assertEqual("LIVE_API", report["provenance"])

    def test_validator_rejects_unknown_or_path_traversal_dataset_ids(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"ARTIFACT_INPUT_DIR": directory}
        ):
            for dataset_id in ("../../secret", "fred_../secret"):
                with self.subTest(dataset_id=dataset_id), self.assertRaises(ValueError):
                    validate_time_order_and_missingness.func(dataset_id, "date")


if __name__ == "__main__":
    unittest.main()
