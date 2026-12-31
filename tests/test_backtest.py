import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_crisis_backtest_reports


class BacktestTests(unittest.TestCase):
    def _synthetic_prices(self, path: Path) -> None:
        dates = pd.date_range("2007-12-01", "2020-12-31", freq="D")
        # Deterministic, non-constant series with regime changes; test-only data.
        steps = np.where((np.arange(len(dates)) // 60) % 2 == 0, 0.002, -0.002)
        close = 100.0 * np.exp(np.cumsum(steps))
        pd.DataFrame({"datetime": dates, "close": close}).to_csv(path, index=False)

    def test_crisis_reports_are_independent_and_computed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "xau.csv"
            output_dir = root / "reports"
            self._synthetic_prices(csv_path)

            paths = run_crisis_backtest_reports(csv_path, output_dir)

            self.assertEqual(set(paths), {"2008", "2020", "combined", "sensitivity"})
            report_2008 = json.loads(paths["2008"].read_text(encoding="utf-8"))
            report_2020 = json.loads(paths["2020"].read_text(encoding="utf-8"))
            self.assertEqual(report_2008["status"], "COMPUTED")
            self.assertEqual(report_2020["status"], "COMPUTED")
            self.assertEqual(report_2008["crisis"], "2008")
            self.assertEqual(report_2020["crisis"], "2020")
            self.assertEqual(report_2008["transaction_cost_bps"], 7.0)
            self.assertGreater(report_2008["trades"], 0)
            self.assertEqual(report_2008["start_date"], "2008-01-01")
            self.assertEqual(report_2020["start_date"], "2020-01-01")
            self.assertIn("Maximum drawdown", paths["combined"].read_text(encoding="utf-8"))

    def test_missing_input_is_blocked_not_fabricated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = run_crisis_backtest_reports(Path(directory) / "missing.csv", Path(directory) / "reports")
            self.assertEqual(json.loads(paths["2008"].read_text(encoding="utf-8"))["status"], "BLOCKED")
            self.assertEqual(json.loads(paths["2020"].read_text(encoding="utf-8"))["status"], "BLOCKED")


class OverlayReferenceTests(unittest.TestCase):
    def _prices(self):
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(2)
        dates = pd.bdate_range("2007-01-01", periods=3200)
        return pd.DataFrame({"date": dates, "close": 1000 * np.exp(np.cumsum(rng.normal(0, 0.012, len(dates))))})

    def test_overlay_is_flat_during_trend_warmup_and_never_levered(self) -> None:
        from backtest import _positions
        prices = self._prices()
        pos = _positions(prices, 20, overlay=True)
        self.assertTrue((pos.iloc[:199] == 0).all())
        self.assertLessEqual(float(pos.abs().max()), 1.0)

    def test_overlay_has_no_lookahead_and_reports_baseline_for_comparison(self) -> None:
        from backtest import _calculate_report
        prices = self._prices()
        report = _calculate_report(prices, "2008")
        self.assertEqual("xau_usd_20d_momentum_vol10_trend200_reference", report.strategy_name)
        self.assertIsNotNone(report.baseline_max_drawdown_pct)
        self.assertIsNotNone(report.full_history_max_drawdown_pct)
        changed = prices.copy()
        changed.loc[changed.index[-1], "close"] *= 5  # a later price cannot change a 2008 result
        self.assertEqual(report.max_drawdown_pct, _calculate_report(changed, "2008").max_drawdown_pct)


if __name__ == "__main__":
    unittest.main()


class SensitivityTests(BacktestTests):
    def test_sensitivity_grids_are_deterministic_and_cost_monotone(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._synthetic_prices(root / "xau.csv")
            first = run_crisis_backtest_reports(root / "xau.csv", root / "a")["sensitivity"].read_text()
            second = run_crisis_backtest_reports(root / "xau.csv", root / "b")["sensitivity"].read_text()
            self.assertEqual(first, second)
            grid = json.loads(first)["grids"]["2008"]
            self.assertEqual(3, len(grid["lookback"]))
            self.assertEqual(4, len(grid["transaction_cost"]))
            self.assertEqual(2, len(grid["window_offset"]))
            net = [c["net_return_pct"] for c in grid["transaction_cost"]]
            self.assertEqual(net, sorted(net, reverse=True))  # higher cost never improves net return
            self.assertEqual(7.0, grid["transaction_cost"][1]["transaction_cost_bps"])
            base = json.loads((root / "a" / "crisis_2008.json").read_text())
            self.assertAlmostEqual(base["net_return_pct"], grid["transaction_cost"][1]["net_return_pct"])

    def test_missing_prices_block_sensitivity_without_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = run_crisis_backtest_reports(root / "missing.csv", root / "out")
            data = json.loads(paths["sensitivity"].read_text())
        self.assertEqual("BLOCKED", data["status"])
        self.assertEqual({}, data["grids"])
