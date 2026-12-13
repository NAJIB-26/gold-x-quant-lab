import tempfile
import unittest
from pathlib import Path

import pandas as pd

from paper_execution_engine import PaperExecutionEngine
from paper_execution_ledger import PaperExecutionLedger
from paper_execution_metrics import summarize_run


class PaperExecutionEngineTests(unittest.TestCase):
    def _prices(self, values):
        return pd.DataFrame({"datetime": pd.date_range("2020-01-01", periods=len(values), freq="D"), "close": values})

    def _signal(self, **overrides):
        signal = {
            "signal_id": "sig-engine",
            "signal_type": "experimental_decision",
            "paper_only": True,
            "live_execution_allowed": False,
            "action": "BUY",
            "horizon": "daily",
            "anchor_date": "2020-01-03",
            "anchor_price": 100.0,
            "expected_range": {"low": 98.0, "high": 110.0},
            "entry_price": 100.0,
            "take_profit": 110.0,
            "stop_loss": 98.0,
            "policy_version": "agent_signal_v1",
        }
        signal.update(overrides)
        return signal

    def _engine(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        ledger = PaperExecutionLedger(Path(directory.name) / "events.jsonl")
        return PaperExecutionEngine(ledger), ledger

    def test_engine_settles_trade_and_hash_chain_is_valid(self):
        engine, ledger = self._engine()
        output = engine.execute_run([self._signal()], self._prices([98, 99, 100, 111]), run_id="run-1", input_snapshot_id="prices-1")
        self.assertEqual(output["results"][0]["settlement"]["status"], "EXECUTED")
        self.assertEqual(output["results"][0]["settlement"]["exit_reason"], "horizon_end")
        self.assertEqual(ledger.verify_chain(), [])
        self.assertTrue(output["paper_only"])
        self.assertFalse(output["live_execution_allowed"])

    def test_duplicate_signal_does_not_execute_twice(self):
        engine, ledger = self._engine()
        signal = self._signal()
        engine.execute_run([signal], self._prices([98, 99, 100, 111]), run_id="run-1", input_snapshot_id="prices-1")
        second = engine.execute_run([signal], self._prices([98, 99, 100, 111]), run_id="run-1", input_snapshot_id="prices-1")
        self.assertEqual(second["results"][0]["status"], "DUPLICATE")
        self.assertEqual(len([event for event in ledger.all() if event.event_type == "POSITION_OPENED"]), 1)

    def test_non_paper_signal_is_blocked(self):
        engine, ledger = self._engine()
        output = engine.execute_run([self._signal(paper_only=False, live_execution_allowed=True)], self._prices([98, 99, 100, 111]), run_id="run-1", input_snapshot_id="prices-1")
        self.assertEqual(output["results"][0]["status"], "BLOCKED")
        self.assertEqual(ledger.all()[-1].event_type, "BLOCKED")

    def test_insufficient_data_is_not_a_completed_trade(self):
        engine, _ = self._engine()
        output = engine.execute_run([self._signal()], self._prices([98, 99, 100]), run_id="run-1", input_snapshot_id="prices-1")
        self.assertEqual(output["results"][0]["settlement"]["status"], "INSUFFICIENT_DATA")
        metrics = summarize_run(output)
        self.assertEqual(metrics["settled_count"], 0)
        self.assertEqual(metrics["quality_status"], "LOW_SAMPLE")

    def test_metrics_reject_live_flag_and_count_statuses(self):
        engine, _ = self._engine()
        output = engine.execute_run([self._signal()], self._prices([98, 99, 100, 111]), run_id="run-1", input_snapshot_id="prices-1")
        metrics = summarize_run(output)
        self.assertEqual(metrics["status_counts"]["EXECUTED"], 1)
        self.assertTrue(metrics["paper_only"])
        self.assertFalse(metrics["live_execution_allowed"])


if __name__ == "__main__":
    unittest.main()
