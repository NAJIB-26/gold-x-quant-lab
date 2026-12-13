import unittest

from research_signals import ResearchSignal, signal_from_payload


class ResearchSignalTests(unittest.TestCase):
    def _signal(self, **overrides):
        values = {
            "signal_id": "sig-test", "run_id": "run-test", "agent": "Professional Trader",
            "created_at_utc": "2026-01-01T00:00:00+00:00", "action": "BUY", "horizon": "3m",
            "anchor_date": "2026-01-01", "anchor_price": 100.0, "range_low": 105.0,
            "range_high": 120.0, "agent_confidence": 0.7, "rationale_summary": "test",
            "evidence": [{"type": "metric", "description": "test"}],
            "failure_condition": "close below stop", "data_gaps": [],
        }
        values.update(overrides)
        return ResearchSignal(**values)

    def test_valid_signal_is_paper_only(self):
        signal = self._signal()
        self.assertEqual(signal.validate(), [])
        payload = signal.to_dict()
        self.assertTrue(payload["paper_only"])
        self.assertFalse(payload["live_execution_allowed"])
        self.assertEqual(payload["confidence_type"], "subjective_uncalibrated")

    def test_live_or_calibrated_claim_is_rejected(self):
        self.assertTrue(self._signal(live_execution_allowed=True).validate())
        self.assertTrue(self._signal(confidence_type="calibrated_probability").validate())

    def test_nested_signal_is_extracted_from_metrics(self):
        payload = {
            "run_id": "run-test", "generated_at_utc": "2026-01-01T00:00:00+00:00",
            "metrics": {"experimental_signal": {
                "action": "SELL", "horizon": "daily", "anchor_date": "2026-01-01",
                "anchor_price": 100.0, "expected_range": {"low": 90.0, "high": 98.0},
                "agent_confidence": 0.5, "rationale_summary": "test", "evidence": [],
                "failure_condition": "close above stop", "data_gaps": [],
            }},
        }
        signal = signal_from_payload(payload, run_id="run-test", agent="Quant Researcher", created_at_utc=payload["generated_at_utc"])
        self.assertIsNotNone(signal)
        self.assertEqual(signal.action, "SELL")
        self.assertEqual(signal.validate(), [])


if __name__ == "__main__":
    unittest.main()
