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

            self.assertEqual(set(paths), {"2008", "2020", "combined"})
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


if __name__ == "__main__":
    unittest.main()
