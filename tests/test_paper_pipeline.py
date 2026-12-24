import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import RISK_DRAWDOWN_LIMIT_PCT
from paper_pipeline import PAPER_MAX_DRAWDOWN_PCT, extract_signals, run_paper_pipeline


def _prices(path: Path) -> None:
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    close = 3000 + np.arange(60) * 2.0
    pd.DataFrame({"datetime": dates, "close": close}).to_csv(path, index=False)


def _signal(**over):
    base = {
        "signal_id": "s1", "run_id": "r", "agent": "Trader", "action": "BUY", "horizon": "monthly",
        "anchor_date": "2026-01-10", "anchor_price": 3018.0, "range_low": 3050.0, "range_high": 3150.0,
        "entry_price": 3018.0, "take_profit": 3120.0, "stop_loss": 2980.0, "status": "PROPOSED",
        "paper_only": True, "live_execution_allowed": False,
    }
    base.update(over)
    return base


class PaperPipelineTests(unittest.TestCase):
    def test_paper_halt_is_tighter_than_research_limit(self):
        self.assertLess(PAPER_MAX_DRAWDOWN_PCT * 100, RISK_DRAWDOWN_LIMIT_PCT)

    def test_no_signals_is_reported_not_invented(self):
        with tempfile.TemporaryDirectory() as d:
            result = run_paper_pipeline({"agents": [{"agent": "x"}]}, Path(d) / "p.csv", Path(d) / "o", run_id="r", cio_status="NO_GO")
            self.assertEqual("NO_SIGNALS", result["status"])
            self.assertFalse(result["approved_by_cio"])
            self.assertTrue(result["paper_only"] and not result["live_execution_allowed"])

    def test_signal_runs_through_risk_then_execution_and_is_labelled_unapproved(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _prices(root / "p.csv")
            trace = {"agents": [{"agent": "Trader", "experimental_signal": _signal()}]}
            result = run_paper_pipeline(trace, root / "p.csv", root / "out", run_id="r1", cio_status="NO_GO")
            self.assertEqual("COMPLETED", result["status"])
            self.assertFalse(result["approved_by_cio"])
            self.assertEqual("APPROVED_FOR_PAPER", result["risk_decisions"][0]["status"])
            self.assertEqual(1, len(result["results"]))
            self.assertEqual([], result["ledger_errors"])
            saved = json.loads((root / "out" / "paper_result.json").read_text())
            self.assertEqual("SHADOW", saved["mode"])

    def test_risk_engine_blocks_a_signal_without_a_valid_stop(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _prices(root / "p.csv")
            bad = _signal(stop_loss=3100.0)  # stop above entry for a long
            result = run_paper_pipeline({"agents": [{"experimental_signal": bad}]}, root / "p.csv", root / "o", run_id="r2", cio_status="NO_GO")
            self.assertEqual(1, result["rejected_by_risk"])
            self.assertEqual([], result["results"])

    def test_missing_price_file_blocks_without_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            trace = {"agents": [{"experimental_signal": _signal()}]}
            result = run_paper_pipeline(trace, Path(d) / "none.csv", Path(d) / "o", run_id="r3", cio_status=None)
            self.assertEqual("BLOCKED", result["status"])
            self.assertEqual(1, len(extract_signals(trace)))


if __name__ == "__main__":
    unittest.main()


class HorizonAliasTests(unittest.TestCase):
    def test_forecast_style_horizon_labels_are_accepted_not_blocked(self):
        for label, bars in (("1m", 21), ("1d", 1), ("1w", 5), ("12m", 252)):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                _prices(root / "p.csv")
                trace = {"agents": [{"experimental_signal": _signal(horizon=label)}]}
                result = run_paper_pipeline(trace, root / "p.csv", root / "o", run_id="r", cio_status="NO_GO")
                self.assertEqual(1, len(result["results"]), label)
                self.assertNotIn("unsupported horizon", json.dumps(result), label)
        from paper_execution_engine import HORIZON_BARS, normalize_horizon
        self.assertEqual(21, HORIZON_BARS[normalize_horizon("1M")])
