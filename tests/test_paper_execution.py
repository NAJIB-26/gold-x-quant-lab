import unittest

import numpy as np
import pandas as pd

from decision_policy import RangeDecisionPolicy
from paper_execution import execute_decision


class PaperExecutionTests(unittest.TestCase):
    def _record(self):
        return {
            "scenario_id": "scn-test",
            "anchor_date": "2020-01-03",
            "anchor_price": 100.0,
            "horizon_bars": 4,
            "scenario": "bullish",
            "low": 98.0,
            "high": 110.0,
        }

    def _prices(self, values):
        dates = pd.date_range("2020-01-01", periods=len(values), freq="D")
        return pd.DataFrame({"datetime": dates, "close": values})

    def test_bullish_range_produces_buy_and_take_profit(self):
        record = self._record()
        decision = RangeDecisionPolicy().decide(record)
        self.assertEqual(decision.action, "BUY")
        trade = execute_decision(decision, record, self._prices([98, 99, 101, 105, 111, 112, 113]))
        self.assertEqual(trade.status, "EXECUTED")
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertGreater(trade.net_return_pct, 0.0)

    def test_hold_has_no_market_exposure(self):
        record = dict(self._record(), scenario="base")
        decision = RangeDecisionPolicy().decide(record)
        trade = execute_decision(decision, record, self._prices([98, 99, 101, 105, 111, 112, 113]))
        self.assertEqual(decision.action, "HOLD")
        self.assertEqual(trade.status, "NO_ACTION")
        self.assertEqual(trade.net_return_pct, 0.0)

    def test_entry_is_next_close_not_anchor_close(self):
        record = self._record()
        decision = RangeDecisionPolicy().decide(record)
        trade = execute_decision(decision, record, self._prices([100, 101, 100, 1000, 103, 104, 105]))
        self.assertEqual(trade.entry_date, "2020-01-04")
        self.assertGreater(trade.entry_price, 900.0)

    def test_future_after_horizon_does_not_change_trade(self):
        record = self._record()
        decision = RangeDecisionPolicy().decide(record)
        base = self._prices([98, 99, 101, 105, 106, 107, 108])
        altered = self._prices([98, 99, 101, 105, 106, 107, 108, 10000, 10000])
        first = execute_decision(decision, record, base)
        second = execute_decision(decision, record, altered)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_short_policy_uses_directional_returns(self):
        record = dict(self._record(), scenario="bearish", low=90.0, high=98.0)
        decision = RangeDecisionPolicy().decide(record)
        self.assertEqual(decision.action, "SELL")
        trade = execute_decision(decision, record, self._prices([100, 99, 97, 94, 89, 88, 87]))
        self.assertEqual(trade.exit_reason, "take_profit")
        self.assertGreater(trade.net_return_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
