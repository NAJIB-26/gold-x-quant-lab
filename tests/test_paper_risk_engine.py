import tempfile
import unittest
from pathlib import Path

from paper_capital_ledger import PaperCapitalLedger
from paper_risk_engine import PaperRiskCapitalEngine
from paper_risk_models import PaperRiskConfig
from paper_risk_sizing import size_position


class PaperRiskCapitalEngineTests(unittest.TestCase):
    def setUp(self):
        self.config = PaperRiskConfig(
            initial_capital=10_000.0,
            risk_per_trade_pct=0.01,
            max_gross_exposure_pct=1.0,
            max_net_exposure_pct=1.0,
            max_concurrent_positions=2,
            max_symbol_concentration_pct=1.0,
            max_daily_loss_pct=0.03,
            max_drawdown_pct=0.10,
            quantity_step=1.0,
        )
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.ledger = PaperCapitalLedger(Path(self.directory.name) / "risk-events.jsonl")
        self.engine = PaperRiskCapitalEngine(self.config, self.ledger)
        self.snapshot = self.engine.initial_snapshot(run_id="risk-run")

    def _signal(self, **overrides):
        signal = {
            "signal_id": "sig-risk",
            "action": "BUY",
            "paper_only": True,
            "live_execution_allowed": False,
            "anchor_price": 100.0,
            "entry_price": 100.0,
            "stop_loss": 98.0,
            "symbol": "XAU/USD",
        }
        signal.update(overrides)
        return signal

    def test_sizing_is_deterministic_and_respects_step(self):
        first = size_position(equity=10_000, entry_price=100, stop_loss=98, direction=1, config=self.config)
        second = size_position(equity=10_000, entry_price=100, stop_loss=98, direction=1, config=self.config)
        self.assertEqual(first, second)
        self.assertEqual(first.quantity, 45.0)
        self.assertLessEqual(first.planned_risk_amount, 100.0)

    def test_missing_stop_is_blocked(self):
        decision = self.engine.evaluate(self._signal(stop_loss=None), self.snapshot, [], run_id="risk-run")
        self.assertEqual(decision.status, "BLOCKED_DATA")
        self.assertEqual(decision.quantity, 0.0)

    def test_wrong_side_stop_is_blocked(self):
        decision = self.engine.evaluate(self._signal(stop_loss=101.0), self.snapshot, [], run_id="risk-run")
        self.assertEqual(decision.status, "BLOCKED_DATA")
        self.assertTrue(decision.blocking_reasons)

    def test_exposure_limit_rejects_new_position(self):
        open_positions = [{"symbol": "XAU/USD", "direction": 1, "notional": 9_500.0}]
        decision = self.engine.evaluate(self._signal(), self.snapshot, open_positions, run_id="risk-run")
        self.assertEqual(decision.status, "REJECTED_LIMIT")
        self.assertTrue(any("gross_exposure" in reason for reason in decision.blocking_reasons))

    def test_hold_is_not_sized(self):
        decision = self.engine.evaluate(self._signal(action="HOLD"), self.snapshot, [], run_id="risk-run")
        self.assertEqual(decision.status, "CLOSED")
        self.assertEqual(decision.quantity, 0.0)

    def test_settlement_updates_equity_and_halts_on_drawdown(self):
        settlement = {"notional": 9_000.0, "net_return_pct": -12.0}
        updated = self.engine.apply_settlement(self.snapshot, settlement, run_id="risk-run")
        self.assertLess(updated.equity, self.snapshot.equity)
        self.assertEqual(updated.risk_state, "HALTED")
        self.assertGreater(updated.drawdown_pct, self.config.max_drawdown_pct)

    def test_risk_events_have_valid_hash_chain(self):
        self.engine.evaluate(self._signal(), self.snapshot, [], run_id="risk-run")
        self.assertEqual(self.ledger.verify_chain(), [])
        self.assertTrue(all(event.paper_only and not event.live_execution_allowed for event in self.ledger.all()))

    def test_live_execution_config_is_rejected(self):
        with self.assertRaises(ValueError):
            PaperRiskCapitalEngine(PaperRiskConfig(initial_capital=1000, live_execution_allowed=True))


if __name__ == "__main__":
    unittest.main()
