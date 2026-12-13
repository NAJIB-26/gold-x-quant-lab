import unittest

import numpy as np
import pandas as pd

from scenario_evaluator import evaluate_scenarios


class ScenarioEvaluatorTests(unittest.TestCase):
    def _prices(self):
        dates = pd.date_range("2020-01-01", periods=260, freq="D")
        # A deterministic upward path with a small repeating pullback.
        close = 100.0 + np.arange(len(dates), dtype=float) * 0.2
        return pd.DataFrame({"datetime": dates, "close": close})

    def test_historical_coverage_is_deterministic(self):
        scenarios = [{
            "horizon": "daily", "scenario": "base", "low": 100.0, "high": 101.0,
            "rationale": "test range", "evidence": [{"type": "file", "description": "test"}],
        }]
        first = evaluate_scenarios(self._prices(), scenarios, min_observations=30)
        second = evaluate_scenarios(self._prices(), scenarios, min_observations=30)
        self.assertEqual(first, second)
        result = first["evaluations"][0]
        self.assertEqual(result["status"], "EVALUATED")
        self.assertEqual(result["historical_observations"], 259)
        self.assertIsNotNone(result["historical_coverage_pct"])
        self.assertIn(result["anchor_trend_regime"], {"bullish", "bearish", "neutral"})
        self.assertIn(result["anchor_volatility_regime"], {"low", "normal", "high"})
        self.assertGreaterEqual(result["conditional_observations"], 1)
        self.assertGreaterEqual(result["conditional_observations"], 30)
        self.assertEqual(result["conditional_status"], "EVALUATED")

    def test_old_as_of_gets_realized_check(self):
        scenarios = [{
            "horizon": "monthly", "scenario": "bullish", "as_of": "2020-02-01",
            "low": 100.0, "high": 110.0, "rationale": "test range",
            "evidence": [{"type": "file", "description": "test"}],
        }]
        report = evaluate_scenarios(self._prices(), scenarios, min_observations=30)
        result = report["evaluations"][0]
        self.assertIsNotNone(result["realized_date"])
        self.assertIsNotNone(result["realized_return_pct"])
        self.assertIsNotNone(result["realized_in_range"])

    def test_invalid_scenario_is_blocked(self):
        report = evaluate_scenarios(self._prices(), [{
            "horizon": "monthly", "scenario": "base", "low": 110.0, "high": 100.0,
            "rationale": "bad", "evidence": [{"type": "file", "description": "test"}],
        }])
        self.assertEqual(report["evaluations"][0]["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
