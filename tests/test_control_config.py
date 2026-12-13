import unittest

from control_config import ControlConfig, advisory_score


class ControlConfigTests(unittest.TestCase):
    def test_weights_must_sum_to_one(self):
        self.assertEqual(ControlConfig(risk_weight=0.4, cio_weight=0.6).validate(), [])
        self.assertTrue(ControlConfig(risk_weight=0.4, cio_weight=0.5).validate())

    def test_gate_override_is_rejected(self):
        self.assertTrue(ControlConfig(official_gate_override_allowed=True).validate())

    def test_advisory_score_does_not_claim_official_override(self):
        config = ControlConfig(risk_weight=0.7, cio_weight=0.3)
        score = advisory_score({"RISK_GATE": {"status": "PASS"}, "CIO_GATE": {"status": "NO_GO"}}, config)
        self.assertEqual(score["weighted_advisory_score"], 0.7)
        self.assertFalse(score["official_gate_override_allowed"])
        self.assertIn("advisory_only", score["interpretation"])


if __name__ == "__main__":
    unittest.main()
