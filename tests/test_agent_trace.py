import unittest

from agent_trace import build_agent_trace, normalize_agent_output


class AgentTraceTests(unittest.TestCase):
    def test_trace_contains_eight_agents_and_auditable_fields(self):
        raw = [
            '{"gate":"DATA_GATE","status":"BLOCKED","summary":"Missing FRED","metrics":{},"thresholds":{},"evidence":[],"blocking_reasons":["key missing"],"resource_requests":[{"resource":"FRED_API_KEY","reason":"fetch data","required_for":"DATA_GATE"}]}'
        ]
        trace = build_agent_trace(raw, "run-test")
        self.assertEqual(len(trace["agents"]), 8)
        first = trace["agents"][0]
        for field in ("summary", "evidence", "decision", "certainty", "tools_used", "data_gaps", "blocking_reasons", "next_step"):
            self.assertIn(field, first)
        self.assertEqual(first["decision"], "BLOCKED")
        self.assertEqual(first["data_gaps"][0]["resource"], "FRED_API_KEY")
        self.assertEqual(first["signal_extraction"]["status"], "no_signal")
        self.assertNotIn("chain_of_thought", trace)

    def test_unstructured_output_is_blocked_and_handed_off(self):
        trace = build_agent_trace(["private-looking prose"], "run-test")
        first = trace["agents"][0]
        self.assertEqual(first["decision"], "HYPOTHESIS_REGISTER")
        self.assertEqual(first["certainty"], "review")
        self.assertEqual(first["blocking_reasons"], [])
        self.assertEqual(first["handoff_to"], "Data Engineer")

    def test_economist_text_becomes_hypothesis_register(self):
        result = normalize_agent_output("Economist", "Rates remain restrictive; test gold downside.")
        self.assertEqual(result["decision"], "HYPOTHESIS_REGISTER")
        self.assertEqual(result["certainty"], "review")
        self.assertEqual(result["blocking_reasons"], [])

    def test_empty_economist_output_is_unstructured_failure(self):
        result = normalize_agent_output("Economist", "   ")
        self.assertEqual(result["decision"], "UNSTRUCTURED_OUTPUT")
        self.assertTrue(result["blocking_reasons"])

    def test_data_engineer_text_note_is_deterministic_gate(self):
        result = normalize_agent_output("Data Engineer", "Dataset fetch completed successfully.")
        self.assertEqual(result["decision"], "DATA_GATE_COMPUTED")
        self.assertFalse(result["blocking_reasons"])

    def test_data_engineer_empty_output_still_fails(self):
        result = normalize_agent_output("Data Engineer", "  ")
        self.assertEqual(result["decision"], "UNSTRUCTURED_OUTPUT")

    def test_gate_json_requires_status_and_summary(self):
        result = normalize_agent_output("Data Engineer", '{"metrics": {}}')
        self.assertEqual(result["decision"], "UNSTRUCTURED_OUTPUT")
        self.assertTrue(result["blocking_reasons"])


if __name__ == "__main__":
    unittest.main()


class DataEngineerTextTests(unittest.TestCase):
    def test_data_engineer_one_line_note_is_not_a_failure(self):
        from agent_trace import normalize_agent_output
        record = normalize_agent_output("Data Engineer", "Loaded: FRED and XAU_USD datasets.")
        self.assertEqual(record["decision"], "DATA_GATE_COMPUTED")
        self.assertEqual(record["blocking_reasons"], [])


class NotRunTests(unittest.TestCase):
    def test_stages_after_a_stopped_run_are_not_run_not_failed(self):
        from agent_trace import build_agent_trace
        trace = build_agent_trace(["hypotheses text", "Loaded: x"], "r")
        later = trace["agents"][2:]
        self.assertTrue(all(item["decision"] == "NOT_RUN" for item in later))
        self.assertTrue(all(not item["blocking_reasons"] for item in later))
