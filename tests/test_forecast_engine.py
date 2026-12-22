import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_engine as fe
import forecast_registry as fr


def synthetic_prices(n=3200, seed=3, vol=0.01):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n)
    return pd.Series(1500 * np.exp(np.cumsum(rng.normal(0, vol, n))), index=dates)


class ForecastEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = synthetic_prices()
        cls.doc = fe.build_forecast(cls.prices)

    def test_mandatory_experimental_flags(self):
        self.assertTrue(self.doc["experimental"])
        self.assertTrue(self.doc["paper_only"])
        self.assertFalse(self.doc["live_execution_allowed"])
        self.assertEqual("UNVALIDATED", self.doc["evidence_status"])
        self.assertIn("EXPERIMENTAL RESEARCH ONLY", self.doc["banner"])
        for item in self.doc["horizons"]:
            self.assertEqual("UNVALIDATED", item["evidence_status"])
            self.assertTrue(item["warnings"])

    def test_all_five_horizons_with_ordered_quantiles_and_no_change_median(self):
        self.assertEqual(["1d", "1m", "3m", "6m", "12m"], [h["label"] for h in self.doc["horizons"]])
        for item in self.doc["horizons"]:
            q = item["quantile_prices"]
            self.assertLess(q["p10"], q["p25"])
            self.assertLess(q["p25"], q["p50"])
            self.assertLess(q["p50"], q["p75"])
            self.assertLess(q["p75"], q["p90"])
            self.assertAlmostEqual(item["anchor_price"], q["p50"], delta=0.02)

    def test_longer_horizons_are_wider(self):
        widths = [h["quantile_prices"]["p90"] - h["quantile_prices"]["p10"] for h in self.doc["horizons"]]
        self.assertEqual(sorted(widths), widths)

    def test_calibration_brings_walk_forward_coverage_near_nominal(self):
        for item in self.doc["horizons"]:
            walk = item["walk_forward"]
            self.assertGreater(walk["n"], 50)
            self.assertTrue(0.5 <= walk["calibration_k"] <= 2.0)
            self.assertGreater(walk["raw_coverage80"], 0.6)

    def test_live_price_moves_only_the_daily_fan(self):
        live = fe.build_forecast(self.prices, live_price=float(self.prices.iloc[-1]) * 1.02, evaluate=False)
        daily = live["horizons"][0]
        self.assertTrue(daily["live_anchor"])
        self.assertAlmostEqual(float(self.prices.iloc[-1]) * 1.02, daily["quantile_prices"]["p50"], delta=0.05)
        self.assertFalse(live["horizons"][1]["live_anchor"])

    def test_no_look_ahead_in_walk_forward(self):
        altered = self.prices.copy()
        altered.iloc[-1] *= 3  # change only the final price
        base = fe.walk_forward(self.prices, 21)
        changed = fe.walk_forward(altered, 21)
        self.assertEqual(base["n"], changed["n"])
        # The last origin's outcome differs, earlier ones cannot: coverage changes by at most one origin.
        self.assertLessEqual(abs(base["raw_coverage80"] - changed["raw_coverage80"]), 1 / base["n"] + 1e-9)

    def test_bad_inputs_raise_instead_of_inventing_data(self):
        with self.assertRaises(fe.ForecastDataError):
            fe.load_prices("/nonexistent/XAU_USD.csv")
        with self.assertRaises(fe.ForecastDataError):
            fe.forecast_horizon(self.prices, "1d", anchor_price=-5, evaluate=False)
        with tempfile.TemporaryDirectory() as tmp:
            short = Path(tmp) / "p.csv"
            pd.DataFrame({"datetime": ["2020-01-01"], "close": [1500]}).to_csv(short, index=False)
            with self.assertRaises(fe.ForecastDataError):
                fe.load_prices(short)

    def test_promotion_is_never_automatic(self):
        self.assertEqual("NOT_PROMOTED", fe.promotion_status([])["status"])
        good = [{"in_p10_p90": i % 5 != 0} for i in range(40)]  # 80% coverage
        self.assertEqual("ELIGIBLE_FOR_HUMAN_REVIEW", fe.promotion_status(good)["status"])
        bad = [{"in_p10_p90": i % 2 == 0} for i in range(40)]
        self.assertEqual("NOT_PROMOTED", fe.promotion_status(bad)["status"])


class RegistryTests(unittest.TestCase):
    def test_log_is_idempotent_hash_chained_and_resolves_when_target_is_reached(self):
        prices = synthetic_prices(n=2600)
        history = prices.iloc[:-30]
        doc = fe.build_forecast(history, evaluate=False)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(5, fr.log_forecasts(doc, tmp))
            self.assertEqual(0, fr.log_forecasts(doc, tmp))
            self.assertTrue(fr.verify_chain(Path(tmp) / fr.ISSUED))
            resolved = fr.resolve_forecasts(prices, tmp)
            labels = sorted(r["label"] for r in resolved)
            self.assertEqual(["1d", "1m"], labels)  # only horizons whose target date has passed
            self.assertTrue(fr.verify_chain(Path(tmp) / fr.RESOLVED))
            self.assertEqual(2, len(fr.resolve_forecasts(prices, tmp)))  # idempotent

    def test_tampering_breaks_the_chain(self):
        doc = fe.build_forecast(synthetic_prices(), evaluate=False)
        with tempfile.TemporaryDirectory() as tmp:
            fr.log_forecasts(doc, tmp)
            path = Path(tmp) / fr.ISSUED
            lines = path.read_text().splitlines()
            record = json.loads(lines[0])
            record["anchor_price"] = 1.0
            lines[0] = json.dumps(record, sort_keys=True)
            path.write_text("\n".join(lines) + "\n")
            self.assertFalse(fr.verify_chain(path))

    def test_live_anchored_daily_fan_is_not_logged(self):
        prices = synthetic_prices()
        doc = fe.build_forecast(prices, live_price=float(prices.iloc[-1]) * 1.01, evaluate=False)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(4, fr.log_forecasts(doc, tmp))


if __name__ == "__main__":
    unittest.main()


class ForecastUiTests(unittest.TestCase):
    def test_table_has_a_row_per_horizon_and_marks_unvalidated(self):
        from forecast_ui import forecast_table
        doc = fe.build_forecast(synthetic_prices(), evaluate=False)
        table = forecast_table(doc)
        self.assertEqual(5, len(table))
        self.assertTrue((table["الحالة"] == "UNVALIDATED").all())
