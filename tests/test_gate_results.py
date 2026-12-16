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

    def test_pydantic_rejects_missing_and_unknown_gate_fields(self):
        valid = GateResult(
            gate="DATA_GATE", status="PASS", summary="Data validated.", run_id="unit-schema",
            evidence=[Evidence(type="dataset", description="FRED data")],
        ).to_dict()
        missing = dict(valid)
        missing.pop("run_id")
        self.assertTrue(any("run_id" in error for error in validate_gate_result(missing)))
        missing_schema = dict(valid)
        missing_schema.pop("schema_version")
        self.assertTrue(any("schema_version" in error for error in validate_gate_result(missing_schema)))

        extra = dict(valid)
        extra["unreviewed_field"] = "unexpected"
        self.assertTrue(any("unreviewed_field" in error for error in validate_gate_result(extra)))

    def test_agent_json_must_include_schema_version_without_automatic_repair(self):
        raw = (
            '{"gate":"DATA_GATE","status":"PASS",'
            '"generated_at_utc":"2026-01-01T00:00:00Z","run_id":"unit-missing-schema",'
            '"summary":"Data validated.","metrics":{},"thresholds":{},'
            '"evidence":[{"type":"dataset","description":"FRED data"}],'
            '"blocking_reasons":[],"resource_requests":[]}'
        )
        result = parse_gate_output(raw, expected_gate="DATA_GATE", run_id="unit-missing-schema")
        self.assertEqual(result.status, "BLOCKED")
        self.assertIn("schema_version", result.blocking_reasons[0])

    def test_singleton_evidence_object_is_rejected_instead_of_normalized(self):
        raw = (
            '{"schema_version":"1.0","gate":"TRADING_GATE","status":"PASS",'
            '"generated_at_utc":"2026-01-01T00:00:00Z","summary":"Costs checked.",'
            '"run_id":"unit-cost",'
            '"metrics":{},"thresholds":{},'
            '"evidence":{"cost_tool_result":"PASS: commission=5.00 bps"},'
            '"blocking_reasons":[],"resource_requests":[]}'
        )
        result = parse_gate_output(raw, expected_gate="TRADING_GATE", run_id="unit-cost")
        self.assertEqual(result.status, "BLOCKED")
        self.assertTrue(result.blocking_reasons)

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
