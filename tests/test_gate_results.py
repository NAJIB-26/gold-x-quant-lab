import tempfile
import unittest
from pathlib import Path

from gate_results import (
    Evidence,
    GateResult,
    calculate_cio_decision,
    parse_gate_output,
    save_gate_result,
    validate_gate_result,
)


class GateResultsTests(unittest.TestCase):
    def test_pass_requires_evidence_and_round_trips(self):
        result = GateResult(
            gate="AUDIT_GATE",
            status="PASS",
            summary="Audit passed.",
            run_id="unit-pass",
            evidence=[Evidence(type="code_reference", description="audit.py", path="audit.py")],
        )
        self.assertEqual(validate_gate_result(result, expected_gate="AUDIT_GATE"), [])
        with tempfile.TemporaryDirectory() as directory:
            path = save_gate_result(result, directory)
            self.assertEqual(Path(path).name, "audit_gate.json")

    def test_fail_requires_blocking_reason(self):
        result = GateResult(
            gate="RISK_GATE",
            status="FAIL",
            summary="Drawdown failed.",
            run_id="unit-fail",
            blocking_reasons=["Maximum drawdown is above the limit."],
        )
        self.assertEqual(validate_gate_result(result), [])

    def test_blocked_agent_output_is_safe(self):
        result = parse_gate_output("not-json", expected_gate="DATA_GATE", run_id="unit-blocked")
        self.assertEqual(result.status, "BLOCKED")
        self.assertTrue(result.blocking_reasons)
        self.assertEqual(validate_gate_result(result), [])

    def test_json_embedded_in_agent_prose_is_accepted(self):
        raw = (
            "Metadata: {\"attempt\":1}\nHere is the validated result:\n"
            '{"schema_version":"1.0","gate":"DATA_GATE","status":"PASS",'
            '"generated_at_utc":"2026-01-01T00:00:00Z","run_id":"unit-json",'
            '"summary":"Data validated.","metrics":{},"thresholds":{},'
            '"evidence":[{"type":"dataset","description":"FRED data"}],'
            '"blocking_reasons":[],"resource_requests":[]}\n'
            "End."
        )
        result = parse_gate_output(raw, expected_gate="DATA_GATE", run_id="unit-json")
        self.assertEqual(result.status, "PASS")

    def test_singleton_evidence_object_is_normalized(self):
        raw = (
            '{"gate":"TRADING_GATE","status":"PASS",'
            '"generated_at_utc":"2026-01-01T00:00:00Z","summary":"Costs checked.",'
            '"metrics":{},"thresholds":{},'
            '"evidence":{"cost_tool_result":"PASS: commission=5.00 bps"},'
            '"blocking_reasons":[],"resource_requests":[]}'
        )
        result = parse_gate_output(raw, expected_gate="TRADING_GATE", run_id="unit-cost")
        self.assertEqual(result.status, "PASS")
        self.assertEqual(result.evidence[0].type, "tool_result")

    def test_cio_decision_is_deterministic(self):
        gates = {}
        for name in ("DATA_GATE", "AUDIT_GATE", "TRADING_GATE", "RISK_GATE", "STRESS_GATE"):
            gates[name] = GateResult(
                gate=name,
                status="PASS",
                summary="passed",
                run_id="unit-cio",
                evidence=[Evidence(type="metric", description="verified")],
            ).to_dict()
        decision = calculate_cio_decision(gates)
        self.assertEqual(decision.status, "GO_FOR_FURTHER_RESEARCH")
        gates["RISK_GATE"]["status"] = "BLOCKED"
        gates["RISK_GATE"]["blocking_reasons"] = ["missing result"]
        decision = calculate_cio_decision(gates)
        self.assertEqual(decision.status, "NO_GO")


if __name__ == "__main__":
    unittest.main()
