import tempfile
import unittest
from pathlib import Path

import pandas as pd

from policy_expectations import policy_expectation_summary, policy_gap_series


def _write(root: Path, y2: float, upper=4.5, lower=4.25, n=60):
    dates = pd.bdate_range("2026-09-01", periods=n)
    pd.DataFrame({"date": dates, "value": y2}).to_csv(root / "DGS2.csv", index=False)
    # target published on calendar days with a gap: forward-fill must cope
    pd.DataFrame({"date": dates[::3], "value": upper}).to_csv(root / "DFEDTARU.csv", index=False)
    pd.DataFrame({"date": dates[::3], "value": lower}).to_csv(root / "DFEDTARL.csv", index=False)


class PolicyGapTests(unittest.TestCase):
    def test_gap_is_yield_minus_target_midpoint(self):
        with tempfile.TemporaryDirectory() as d:
            _write(Path(d), 4.875)
            gap = policy_gap_series(d)
        self.assertAlmostEqual(0.5, float(gap.iloc[-1]), places=6)

    def test_readings_follow_thresholds(self):
        for y2, expected in ((4.875, "PRICES_TIGHTENING"), (4.375, "PRICES_HOLD"), (3.9, "PRICES_EASING")):
            with tempfile.TemporaryDirectory() as d:
                _write(Path(d), y2)
                summary = policy_expectation_summary(d)
            self.assertEqual("COMPUTED", summary["status"])
            self.assertEqual(expected, summary["reading"], y2)
            self.assertTrue(summary["paper_only"])

    def test_missing_files_block_instead_of_guessing(self):
        with tempfile.TemporaryDirectory() as d:
            summary = policy_expectation_summary(d)
        self.assertEqual("BLOCKED", summary["status"])
        self.assertNotIn("gap_pp", summary)


if __name__ == "__main__":
    unittest.main()
