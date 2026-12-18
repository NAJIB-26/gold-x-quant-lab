from __future__ import annotations

import unittest

from agent_contracts import validate_non_gate_agent_payload


class AgentContractTests(unittest.TestCase):
    def setUp(self):
        self.economist = {
            "schema_version": "agent_payload_v1", "agent": "economist", "status": "PASS",
            "summary": "one falsifiable hypothesis", "hypotheses": [{
                "id": "H1", "target": "XAU/USD return", "horizon": "20d",
                "expected_sign": "positive", "failure_condition": "relationship reverses",
            }], "metrics": {}, "evidence": [], "blocking_reasons": [], "resource_requests": [],
        }

    def test_economist_exact_contract_passes(self):
        self.assertEqual([], validate_non_gate_agent_payload("economist", self.economist))

    def test_unknown_key_is_rejected(self):
        payload = {**self.economist, "extra": "not allowed"}
        self.assertTrue(validate_non_gate_agent_payload("economist", payload))

    def test_wrong_agent_identity_is_rejected(self):
        payload = {**self.economist, "agent": "quant_researcher"}
        self.assertTrue(validate_non_gate_agent_payload("economist", payload))

    def test_quant_requires_structured_experiment(self):
        payload = {
            "schema_version": "agent_payload_v1", "agent": "quant_researcher", "status": "PASS",
            "summary": "experiment", "experiment": {"method": "xgboost"},
            "metrics": {}, "evidence": [], "blocking_reasons": [], "resource_requests": [],
        }
        self.assertTrue(validate_non_gate_agent_payload("quant", payload))


if __name__ == "__main__":
    unittest.main()
