import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import extended_features as xf
import forecast_engine as fe
import improvement_study as im
import xgb_research as xr


def _ohlc(days=3200, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-01", periods=days)
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.004, days)) * close
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + spread, "low": np.minimum(open_, close) - spread,
                         "close": close}, index=dates)


class StatTests(unittest.TestCase):
    def test_dm_detects_a_clear_gain_and_not_noise(self):
        rng = np.random.default_rng(0)
        _, p_noise = im.diebold_mariano(rng.normal(0, 1, 500), lag=3)
        _, p_gain = im.diebold_mariano(rng.normal(0.4, 1, 500), lag=3)
        self.assertGreater(p_noise, 0.01)
        self.assertLess(p_gain, 0.001)

    def test_identical_losses_give_no_evidence(self):
        self.assertEqual((0.0, 0.5), im.diebold_mariano(np.zeros(100), lag=2))


class FanTests(unittest.TestCase):
    def test_ewma_candidate_reproduces_the_engine_for_short_horizons(self):
        ohlc = _ohlc()
        returns = fe._log_returns(ohlc["close"])
        sigma = fe.ewma_sigma(returns)
        for h in (1, 5):
            self.assertEqual(fe._raw_log_fan(returns, h), im.fan_from_sigma(returns, sigma, h))

    def test_regime_fan_falls_back_when_history_is_too_short(self):
        ohlc = _ohlc(days=500)
        returns = fe._log_returns(ohlc["close"])
        self.assertEqual(fe._raw_log_fan(returns, 21), im.regime_fan(returns, np.log(ohlc["close"].to_numpy()), 21, shrink=1.0))

    def test_garman_klass_is_positive_and_har_is_causal(self):
        ohlc = _ohlc()
        var = im.garman_klass_var(ohlc)
        self.assertTrue((var > 0).all())
        altered = var.copy()
        altered[2000:] *= 50
        np.testing.assert_allclose(im.har_sigma(var)[:2000], im.har_sigma(altered)[:2000])
        np.testing.assert_allclose(im.ewma_from_var(var)[:2000], im.ewma_from_var(altered)[:2000])


class StudyTests(unittest.TestCase):
    def test_random_walk_yields_no_accepted_improvement(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            frame = _ohlc(days=2400)
            frame.reset_index(names="datetime").to_csv(root / "XAU_USD.csv", index=False)
            report = im.write_study(root, root / "out")
            self.assertTrue((root / "out" / "improvement_study.md").exists())
        self.assertEqual("NO_IMPROVEMENT_SURVIVES_CORRECTION", report["verdict"])
        self.assertEqual(6 * 6, report["tests_in_family"])
        self.assertTrue(report["paper_only"] and not report["live_execution_allowed"])


def _write_extended(root: Path, with_cot=True):
    rng = np.random.default_rng(8)
    dates = pd.bdate_range("2008-01-01", periods=2300)
    ohlc = _ohlc(days=2300)
    ohlc.reset_index(names="datetime").to_csv(root / "XAU_USD.csv", index=False)
    for name, level in (("DFII10", 0.5), ("DGS10", 2.5), ("DGS2", 1.5), ("T10YIE", 2.0), ("DTWEXBGS", 100.0)):
        pd.DataFrame({"date": dates, "value": level + np.cumsum(rng.normal(0, 0.05, len(dates)))}).to_csv(root / f"{name}.csv", index=False)
    if with_cot:
        weeks = pd.date_range("2008-01-01", periods=480, freq="W-TUE")
        pd.DataFrame({"date": weeks, "mm_long": rng.integers(100000, 200000, len(weeks)), "mm_short": rng.integers(20000, 60000, len(weeks)),
                      "open_interest": rng.integers(400000, 500000, len(weeks))}).to_csv(root / "CFTC_GOLD_COT.csv", index=False)


class ExtendedFeatureTests(unittest.TestCase):
    def test_missing_series_report_blocked_data_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_extended(root, with_cot=False)
            for f in ("DTWEXBGS.csv",):
                (root / f).unlink()
            report = xf.run_extended_study(root)
        self.assertEqual("BLOCKED_DATA_MISSING", report["status"])
        self.assertIn("next_step", report)

    def test_cot_is_unusable_before_its_release_date(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_extended(root)
            idx = pd.bdate_range("2012-01-02", periods=300)
            base = xf.cot_features(root / "CFTC_GOLD_COT.csv", idx)
            changed = pd.read_csv(root / "CFTC_GOLD_COT.csv")
            report_date = pd.Timestamp("2012-06-05")  # a Tuesday
            changed.loc[pd.to_datetime(changed["date"]) == report_date, "mm_long"] = 999999
            changed.to_csv(root / "CFTC_GOLD_COT.csv", index=False)
            after = xf.cot_features(root / "CFTC_GOLD_COT.csv", idx)
            release = report_date + pd.Timedelta(days=xf.COT_RELEASE_LAG_DAYS)
            before_release = idx[idx < release]
            pd.testing.assert_frame_equal(base.loc[before_release], after.loc[before_release])
            self.assertFalse(base.loc[idx[idx >= release][0]].equals(after.loc[idx[idx >= release][0]]))

    def test_dexjpus_is_used_with_extra_lag_when_usd_jpy_is_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_extended(root)
            dates = pd.bdate_range("2008-01-01", periods=2300)
            rng = np.random.default_rng(3)
            pd.DataFrame({"date": dates, "value": 100 + np.cumsum(rng.normal(0, 0.3, len(dates)))}).to_csv(root / "DEXJPUS.csv", index=False)
            pd.DataFrame({"date": dates, "value": 15 + np.cumsum(rng.normal(0, 0.2, len(dates)))}).to_csv(root / "VIXCLS.csv", index=False)
            pd.DataFrame({"datetime": dates, "close": 1.1 + np.cumsum(rng.normal(0, 0.002, len(dates)))}).to_csv(root / "EUR_USD.csv", index=False)
            report = xf.write_extended_study(root, root / "o")
        self.assertTrue(report["available_groups"]["vix_fx"])

    def test_available_groups_are_evaluated_and_never_auto_accepted_on_noise(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_extended(root)
            report = xf.write_extended_study(root, root / "o")
        self.assertEqual("COMPUTED", report["status"])
        self.assertTrue(report["available_groups"]["dollar"] and report["available_groups"]["cftc"])
        self.assertIn("base+dollar", report["variants"])
        self.assertEqual([], report["accepted"])


if __name__ == "__main__":
    unittest.main()
