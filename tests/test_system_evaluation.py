import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import forecast_engine as fe
import system_evaluation as ev


def _random_walk(days=3600, seed=3, drift=0.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-01", periods=days)
    return pd.Series(1000 * np.exp(np.cumsum(rng.normal(drift, 0.01, days))), index=dates)


def _write_inputs(root: Path, prices: pd.Series, seed=4) -> None:
    pd.DataFrame({"datetime": prices.index, "close": prices.values}).to_csv(root / "XAU_USD.csv", index=False)
    rng = np.random.default_rng(seed)
    for name, level in (("DFII10", 0.5), ("DGS10", 2.5), ("DGS2", 1.5), ("T10YIE", 2.0)):
        pd.DataFrame({"date": prices.index, "value": level + np.cumsum(rng.normal(0, 0.02, len(prices)))}).to_csv(root / f"{name}.csv", index=False)


class HelperTests(unittest.TestCase):
    def test_wilson_interval_contains_the_estimate_and_handles_empty(self):
        low, high = ev.wilson(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertEqual([None, None], ev.wilson(0, 0))

    def test_circular_null_does_not_flag_random_predictions(self):
        rng = np.random.default_rng(0)
        pred = np.sign(rng.normal(size=600))
        real = rng.normal(size=600)
        p = ev._circular_p_value(pred, real, ev._hit, rng=np.random.default_rng(1))
        self.assertGreater(p, 0.05)

    def test_circular_null_flags_a_real_signal(self):
        rng = np.random.default_rng(0)
        real = rng.normal(size=600)
        pred = np.sign(real + rng.normal(scale=0.5, size=600))
        self.assertLess(ev._circular_p_value(pred, real, ev._hit, rng=np.random.default_rng(1)), 0.01)


class ForecastWalkForwardTests(unittest.TestCase):
    def test_rows_do_not_depend_on_data_after_their_target_date(self):
        prices = _random_walk()
        altered = prices.copy()
        cut = 3000
        altered.iloc[cut:] *= 2.5  # rewrite everything from session `cut` on
        for label in ("1d", "1m", "3m"):
            a = ev.forecast_rows(prices, label)
            b = ev.forecast_rows(altered, label)
            horizon = fe.HORIZONS[label]
            safe = [i for i in range(len(a)) if fe.MIN_HISTORY + i * ev.STEP + horizon < cut]
            self.assertGreater(len(safe), 100, label)
            pd.testing.assert_frame_equal(a.iloc[safe].reset_index(drop=True), b.iloc[safe].reset_index(drop=True))
            # ...and the rewrite really does change later rows, so the comparison is not vacuous
            self.assertFalse(a.iloc[-5:].reset_index(drop=True).equals(b.iloc[-5:].reset_index(drop=True)), label)

    def test_random_walk_coverage_is_near_nominal_and_skill_is_small(self):
        out = ev.forecast_walk_forward(_random_walk(days=4200, seed=9), "1w")
        self.assertAlmostEqual(0.80, out["coverage80_calibrated_oos"], delta=0.06)
        self.assertLess(abs(out["pinball_skill_calibrated_vs_normal_benchmark"]), 0.05)
        self.assertEqual(out["n"], out["effective_independent_n"])  # 1w origins do not overlap at step 5


class DecisionTests(unittest.TestCase):
    def test_trade_stats_segment_round_trips(self):
        stats = ev.trade_stats(_random_walk(days=3000, seed=2))
        self.assertGreater(stats["round_trips"], 50)
        self.assertTrue(0 <= stats["win_rate"] <= 1)
        self.assertLess(stats["win_rate_ci95"][0], stats["win_rate"])

    def test_yearly_risk_gate_counts_are_consistent(self):
        gate = ev.yearly_risk_gate(_random_walk(days=3000, seed=2))
        self.assertEqual(gate["years_total"], len(gate["years"]))
        self.assertLessEqual(gate["years_both"], min(gate["years_risk_gate_pass"], gate["years_profitable"]))
        for row in gate["years"]:
            self.assertEqual(row["risk_gate_would_pass"], row["max_drawdown_pct"] <= gate["limit_pct"])


class FullReportTests(unittest.TestCase):
    def test_random_walk_gets_no_edge_verdict_and_reports_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_inputs(root, _random_walk(days=3600, seed=11))
            report = ev.write_evaluation(root, root / "out")
            md = (root / "out" / "evaluation_report.md").read_text(encoding="utf-8")
            saved = json.loads((root / "out" / "evaluation_report.json").read_text())
        self.assertEqual("NO_DEMONSTRATED_PREDICTIVE_EDGE", report["overall"])
        self.assertTrue(saved["paper_only"] and not saved["live_execution_allowed"])
        self.assertIn("غير قابل للتقييم تاريخياً", md)
        self.assertEqual(len(fe.HORIZONS), len(saved["price_forecasts"]))


if __name__ == "__main__":
    unittest.main()
