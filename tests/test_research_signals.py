import unittest

from research_signals import NoActionDecision, PartialSignalCandidate, ResearchSignal, SignalCandidate, extract_signal_from_payload, signal_from_payload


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

    def test_fallback_signal_is_accepted_and_marked(self):
        payload = {
            "signal": {
                "action": "BUY", "horizon": "daily", "anchor_date": "2026-01-01",
                "anchor_price": 100.0, "expected_range": {"low": 101.0, "high": 110.0},
                "agent_confidence": 0.6, "rationale_summary": "fallback test",
                "failure_condition": "close below 99", "evidence": [], "data_gaps": [],
            }
        }
        result = extract_signal_from_payload(payload, run_id="r", agent="Professional Trader", created_at_utc="2026-01-01T00:00:00+00:00")
        self.assertEqual(result.status, "success")
        self.assertEqual(result.mode, "fallback")
        self.assertEqual(result.source_path, "signal")
        self.assertTrue(result.paper_execution_allowed)
        self.assertIsInstance(result.candidate, SignalCandidate)
        self.assertNotIsInstance(result.candidate, PartialSignalCandidate)

    def test_partial_candidate_is_diagnostic_only(self):
        payload = {"action": "BUY", "expected_range": {"low": 101.0, "high": 110.0}}
        result = extract_signal_from_payload(payload, run_id="r", agent="Quant Researcher", created_at_utc="2026-01-01T00:00:00+00:00")
        self.assertEqual(result.status, "partial")
        self.assertFalse(result.paper_execution_allowed)
        self.assertIn("anchor_price", result.missing_required_fields)
        self.assertIsInstance(result.candidate, PartialSignalCandidate)
        self.assertFalse(result.to_dict()["candidate"]["paper_execution_allowed"])
        self.assertIsNone(signal_from_payload(payload, run_id="r", agent="Quant Researcher", created_at_utc="2026-01-01T00:00:00+00:00"))

    def test_no_action_without_price_range_is_not_a_signal(self):
        result = extract_signal_from_payload(
            {"action": "NO_ACTION", "summary": "No supported view"},
            run_id="r", agent="CIO", created_at_utc="2026-01-01T00:00:00+00:00",
        )
        self.assertEqual(result.status, "no_action")
        self.assertFalse(result.paper_execution_allowed)
        self.assertIsInstance(result.candidate, NoActionDecision)

    def test_no_signal_is_distinguished_from_partial(self):
        result = extract_signal_from_payload(
            {"status": "PASS", "metrics": {}},
            run_id="r", agent="Risk Manager", created_at_utc="2026-01-01T00:00:00+00:00",
        )
        self.assertEqual(result.status, "no_signal")
        self.assertEqual(result.mode, "none")


if __name__ == "__main__":
    unittest.main()
