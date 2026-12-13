import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scenario_metrics import aggregate_outcomes, binary_metric, grouped_metrics, wilson_interval
from scenario_outcomes import resolve_record
from scenario_registry import ScenarioRegistry, make_record


class ProbabilisticPipelineTests(unittest.TestCase):
    def _prices(self, extra: int = 0):
        dates = pd.date_range("2020-01-01", periods=150 + extra, freq="D")
        close = 100.0 + np.arange(len(dates), dtype=float)
        return pd.DataFrame({"datetime": dates, "close": close})

    def _record(self):
        return make_record(
            {
                "as_of": "2020-01-21",
                "horizon": "daily",
                "scenario": "bullish",
                "low": 121.0,
                "high": 123.0,
                "rationale": "test",
                "evidence": [{"type": "file", "description": "test"}],
                "nominal_coverage": 0.80,
            },
            run_id="run-1",
            anchor_date="2020-01-21",
            anchor_price=120.0,
            horizon_bars=1,
            market_state={"momentum": 0.03, "volatility_ann": 0.2, "trend_regime": "bullish", "volatility_regime": "normal"},
        ).to_dict()

    def test_registry_id_is_deterministic_and_append_only(self):
        record = self._record()
        with tempfile.TemporaryDirectory() as directory:
            registry = ScenarioRegistry(Path(directory) / "registry.jsonl")
            self.assertTrue(registry.append(make_record(
                {k: record[k] for k in ("as_of", "horizon", "scenario", "low", "high", "rationale", "evidence", "nominal_coverage")},
                run_id=record["run_id"], anchor_date=record["anchor_date"], anchor_price=record["anchor_price"],
                horizon_bars=record["horizon_bars"], market_state={"momentum": 0.03, "volatility_ann": 0.2, "trend_regime": "bullish", "volatility_regime": "normal"},
            )))
            self.assertFalse(registry.append(make_record(
                {k: record[k] for k in ("as_of", "horizon", "scenario", "low", "high", "rationale", "evidence", "nominal_coverage")},
                run_id=record["run_id"], anchor_date=record["anchor_date"], anchor_price=record["anchor_price"],
                horizon_bars=record["horizon_bars"], market_state={"momentum": 0.03, "volatility_ann": 0.2, "trend_regime": "bullish", "volatility_regime": "normal"},
            )))
            self.assertEqual(len(list(registry.iter_records())), 1)

    def test_resolution_metrics_are_deterministic(self):
        outcome = resolve_record(self._record(), self._prices())
        self.assertEqual(outcome["status"], "RESOLVED")
        self.assertTrue(outcome["endpoint_hit"])
        self.assertTrue(outcome["path_hit"])
        self.assertTrue(outcome["envelope_hit"])
        self.assertEqual(outcome["path_definition"], "close_only")
        self.assertAlmostEqual(outcome["interval_score_return"], (2 / 120), places=8)

    def test_future_append_does_not_change_completed_outcome(self):
        record = self._record()
        first = resolve_record(record, self._prices())
        future = self._prices(extra=5)
        future.loc[future.index[-5:], "close"] = 10000.0
        second = resolve_record(record, future)
        for key in ("endpoint_price", "endpoint_hit", "path_hit", "envelope_hit", "interval_score_return"):
            self.assertEqual(first[key], second[key])

    def test_incomplete_horizon_is_not_marked_failed(self):
        record = self._record()
        prices = self._prices().iloc[:21]
        outcome = resolve_record(record, prices)
        self.assertEqual(outcome["status"], "INSUFFICIENT_DATA")

    def test_wilson_and_sample_classification(self):
        lower, upper = wilson_interval(7, 10)
        self.assertLess(lower, 0.7)
        self.assertGreater(upper, 0.7)
        self.assertEqual(binary_metric([True] * 7 + [False] * 3)["sample_reliability"], "PRELIMINARY")
        aggregate = aggregate_outcomes([resolve_record(self._record(), self._prices())])
        self.assertIn("wilson_lower", aggregate["endpoint_hit"])
        self.assertEqual(aggregate["resolved_observations"], 1)
        groups = grouped_metrics([resolve_record(self._record(), self._prices())])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["horizon"], "daily")


if __name__ == "__main__":
    unittest.main()
