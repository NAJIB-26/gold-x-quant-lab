import os
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_extra_series as ex  # noqa: E402
import update_market_archive as core  # noqa: E402


def _resp(status=200, payload=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload
    return r


class CftcTests(unittest.TestCase):
    def test_rows_are_validated_and_keyed_by_report_date(self):
        payload = [{"report_date_as_yyyy_mm_dd": "2026-12-15T00:00:00.000", "m_money_positions_long_all": "150000.0",
                    "m_money_positions_short_all": "30000", "open_interest_all": "480000"}]
        with patch.object(core, "_get", return_value=_resp(payload=payload)):
            rows = ex.cftc_rows(date(2026, 12, 1), date(2026, 12, 20))
        self.assertEqual([{"date": "2026-12-15", "mm_long": "150000", "mm_short": "30000", "open_interest": "480000"}], rows)

    def test_missing_field_and_http_error_fail_closed(self):
        with patch.object(core, "_get", return_value=_resp(payload=[{"report_date_as_yyyy_mm_dd": "2026-12-15"}])):
            with self.assertRaises(core.ProviderDataError):
                ex.cftc_rows(date(2026, 12, 1), date(2026, 12, 20))
        with patch.object(core, "_get", return_value=_resp(status=500)):
            with self.assertRaises(core.ProviderDataError):
                ex.cftc_rows(date(2026, 12, 1), date(2026, 12, 20))


class NowcastTests(unittest.TestCase):
    def test_unrecognised_page_or_http_error_fails_closed(self):
        with patch.object(core.requests, "get", return_value=MagicMock(status_code=200, text="<html>moved</html>")):
            with self.assertRaises(core.ProviderDataError):
                ex.nowcast_rows(date(2026, 12, 31))
        with patch.object(core.requests, "get", return_value=MagicMock(status_code=403, text="")):
            with self.assertRaises(core.ProviderDataError):
                ex.nowcast_rows(date(2026, 12, 31))


class IsolationTests(unittest.TestCase):
    ENV = {"FRED_API_KEY": "fredsecret", "TWELVE_DATA_API_KEY": "twelvesecret"}

    def test_unsupported_symbol_is_skipped_without_stopping_others_or_leaking_keys(self):
        def fake_twelve(start, end, key, symbol):
            if symbol == "XAG/USD":
                raise core.ProviderDataError("Twelve Data XAG/USD rejected (code 403: plan twelvesecret")
            return [{"datetime": "2026-12-01", "open": "1", "high": "2", "low": "1", "close": "1.5"}]

        with patch.dict(os.environ, self.ENV), \
             patch.object(ex, "archive_access_check", return_value={"reason": "OK"}), \
             patch.object(ex, "_start_for", return_value=date(2026, 12, 1)), \
             patch.object(core, "_fred_rows", return_value=[{"date": "2026-12-01", "value": "1"}]), \
             patch.object(ex, "cftc_rows", return_value=[{"date": "2026-12-01", "mm_long": "1", "mm_short": "1", "open_interest": "2"}]), \
             patch.object(ex, "nowcast_rows", return_value=[{"date": "2026-12-05", "month_mom": "x"}]), \
             patch.object(core, "_twelve_data_collect", side_effect=fake_twelve), \
             patch.object(ex, "append_verified_market_series", return_value={"status": "APPENDED", "appended_rows": 1}) as append:
            results = ex.update_extras(date(2026, 12, 5))
        self.assertEqual("SKIPPED", results["XAG_USD"]["status"])
        self.assertNotIn("twelvesecret", results["XAG_USD"]["reason"])
        for ok in ("DTWEXBGS", "VIXCLS", "CFTC_GOLD_COT", "EUR_USD", "USD_JPY", "DFEDTARU", "DFEDTARL", "DEXJPUS", "CLEVELAND_NOWCAST"):
            self.assertEqual("APPENDED", results[ok]["status"], ok)
        self.assertEqual(9, append.call_count)

    def test_core_series_are_never_touched(self):
        for core_id in ("XAU_USD", "DFII10", "DGS10", "DGS2", "T10YIE"):
            self.assertNotIn(core_id, ex.EXTRA_FRED)
            self.assertNotIn(core_id, ex.EXTRA_TWELVE)

    def test_symbol_parameter_reaches_the_provider_request(self):
        params = core._twelve_params(date(2026, 1, 1), date(2026, 2, 1), "k", None, "EUR/USD")
        self.assertEqual("EUR/USD", params["symbol"])
        self.assertEqual("XAU/USD", core._twelve_params(None, None, "k", 60)["symbol"])


if __name__ == "__main__":
    unittest.main()
