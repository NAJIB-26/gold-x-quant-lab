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

    def test_all_six_horizons_with_ordered_quantiles_and_no_change_median(self):
        self.assertEqual(["1d", "1w", "1m", "3m", "6m", "12m"], [h["label"] for h in self.doc["horizons"]])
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
            self.assertEqual(6, fr.log_forecasts(doc, tmp))
            self.assertEqual(0, fr.log_forecasts(doc, tmp))
            self.assertTrue(fr.verify_chain(Path(tmp) / fr.ISSUED))
            resolved = fr.resolve_forecasts(prices, tmp)
            labels = sorted(r["label"] for r in resolved)
            self.assertEqual(["1d", "1m", "1w"], labels)  # only horizons whose target date has passed
            self.assertTrue(fr.verify_chain(Path(tmp) / fr.RESOLVED))
            self.assertEqual(3, len(fr.resolve_forecasts(prices, tmp)))  # idempotent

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
            self.assertEqual(5, fr.log_forecasts(doc, tmp))


if __name__ == "__main__":
    unittest.main()


class ForecastUiTests(unittest.TestCase):
    def test_table_has_a_row_per_horizon_and_marks_unvalidated(self):
        from forecast_ui import forecast_table
        doc = fe.build_forecast(synthetic_prices(), evaluate=False)
        table = forecast_table(doc)
        self.assertEqual(6, len(table))
        self.assertTrue((table["الحالة"] == "UNVALIDATED").all())


class AccuracyLedgerTests(unittest.TestCase):
    def test_five_session_forecast_is_compared_with_the_price_five_sessions_later(self):
        import forecast_accuracy as fa
        prices = synthetic_prices(n=2600)
        history = prices.iloc[:-10]
        doc = fe.build_forecast(history, evaluate=False, labels=("1w",))
        with tempfile.TemporaryDirectory() as tmp:
            fr.log_forecasts(doc, tmp)
            fr.resolve_forecasts(prices, tmp)
            rows = fa.ledger_rows(tmp)
            self.assertEqual(1, len(rows))
            row = rows[0]
            anchor_pos = prices.index.get_loc(history.index[-1])
            self.assertEqual(round(float(prices.iloc[anchor_pos + 5]), 2), row["realized_price"])
            self.assertEqual(prices.index[anchor_pos + 5].date().isoformat(), row["realized_date"])
            self.assertEqual("LIVE", row["source"])
            self.assertEqual(round(row["realized_price"] - row["forecast_p50"], 2), row["error"])
            paths = fa.write_ledger_files(tmp)
            self.assertIn("realized_price", paths["ledger"].read_text().splitlines()[0])

    def test_pending_forecasts_are_listed_until_resolved(self):
        import forecast_accuracy as fa
        prices = synthetic_prices(n=2600)
        doc = fe.build_forecast(prices, evaluate=False, labels=("1m",))
        with tempfile.TemporaryDirectory() as tmp:
            fr.log_forecasts(doc, tmp)
            fr.resolve_forecasts(prices, tmp)
            self.assertEqual(1, len(fa.pending_rows(tmp)))
            self.assertEqual([], fa.ledger_rows(tmp))

    def test_backfill_is_flagged_idempotent_and_excluded_from_promotion(self):
        import forecast_accuracy as fa
        prices = synthetic_prices(n=3000)
        with tempfile.TemporaryDirectory() as tmp:
            added = fr.backfill_registry(prices, tmp, count=10)
            self.assertGreater(added, 0)
            self.assertEqual(0, fr.backfill_registry(prices, tmp, count=10))
            fr.resolve_forecasts(prices, tmp)
            rows = fa.ledger_rows(tmp)
            self.assertTrue(rows)
            self.assertTrue(all(r["source"] == "BACKFILL" for r in rows))
            self.assertEqual({}, fr.resolved_by_label(tmp))  # promotion sees LIVE only
            self.assertTrue(fr.verify_chain(Path(tmp) / fr.ISSUED))
            stats = fa.summarize(rows)
            self.assertTrue(all(0 <= s["coverage80"] <= 1 for s in stats))

    def test_backfill_uses_only_past_data(self):
        prices = synthetic_prices(n=3000)
        altered = prices.copy()
        altered.iloc[-3:] *= 5
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            fr.backfill_registry(prices, a, count=5)
            fr.backfill_registry(altered, b, count=5)
            first = [r for r in fr._read(Path(a) / fr.ISSUED) if r["label"] == "12m"]
            second = [r for r in fr._read(Path(b) / fr.ISSUED) if r["label"] == "12m"]
            self.assertEqual([r["quantile_prices"] for r in first], [r["quantile_prices"] for r in second])


class ForecastStoreTests(unittest.TestCase):
    def test_pull_and_push_use_the_archive_store(self):
        from unittest.mock import patch
        import forecast_store as store
        with tempfile.TemporaryDirectory() as tmp, \
             patch("audit_store._get_file", side_effect=lambda p, archive=True: b"x\n" if p.endswith("issued.jsonl") else None) as get, \
             patch("audit_store._commit_files") as commit:
            fetched = store.pull_registry(tmp)
            self.assertEqual(["issued.jsonl"], fetched)
            self.assertTrue(all(call.kwargs["archive"] for call in get.call_args_list))
            (Path(tmp) / "resolved.jsonl").write_text("y\n")
            pushed = store.push_registry(tmp, "msg")
            self.assertEqual(["forecast-registry/issued.jsonl", "forecast-registry/resolved.jsonl"], pushed)
            commit.assert_called_once()


class AccuracyUiTests(unittest.TestCase):
    def test_ledger_table_shows_forecast_beside_realized_price(self):
        from forecast_ui import ledger_table
        table = ledger_table([{
            "source": "LIVE", "label": "1w", "anchor_date": "2026-12-01", "target_date": "2026-12-08",
            "forecast_p50": 3600.0, "forecast_p10": 3500.0, "forecast_p90": 3700.0,
            "realized_price": 3625.5, "realized_date": "2026-12-08", "error": 25.5,
            "abs_pct_error": 0.7083, "in_p10_p90": True,
        }])
        self.assertEqual(3625.5, table.iloc[0]["السعر الفعلي"])
        self.assertEqual("نعم", table.iloc[0]["داخل P10–P90"])
        self.assertEqual("5 جلسات", table.iloc[0]["الأفق"])
