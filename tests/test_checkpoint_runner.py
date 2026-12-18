import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from checkpoint_runner import AGENT_KEYS, input_fingerprint, latest_resumable_run, run_checkpointed_crew


def _economist_payload():
    return {
        "schema_version": "agent_payload_v1", "agent": "economist", "status": "PASS",
        "summary": "hypothesis register", "hypotheses": [{
            "id": "H1", "target": "gold returns", "horizon": "20d",
            "expected_sign": "positive", "failure_condition": "relationship reverses",
        }], "metrics": {}, "evidence": [], "blocking_reasons": [], "resource_requests": [],
    }


def _quant_payload():
    return {
        "schema_version": "agent_payload_v1", "agent": "quant_researcher", "status": "PASS",
        "summary": "experiment design", "experiment": {
            "method": "walk-forward", "target": "gold returns", "horizon": "20d",
            "validation_plan": "purged sequential folds", "code_or_artifact": "test fixture",
            "metrics": {}, "limitations": [],
        }, "metrics": {}, "evidence": [], "blocking_reasons": [], "resource_requests": [],
    }


class FakeCrew:
    calls = 0
    fail_once = True

    def __init__(self, agents, tasks, **kwargs):
        self.agent = agents[0]

    def kickoff(self):
        FakeCrew.calls += 1
        role = self.agent.role
        if role == "Agent 2" and FakeCrew.fail_once:
            FakeCrew.fail_once = False
            raise RuntimeError("simulated provider failure gsk_abcdefghijklmnopqrstuvwxyz123456")
        gate = {
            "Agent 2": "DATA_GATE",
            "Agent 4": "AUDIT_GATE",
            "Agent 5": "TRADING_GATE",
            "Agent 6": "RISK_GATE",
            "Agent 7": "STRESS_GATE",
            "Agent 8": "CIO_GATE",
        }.get(role)
        if role == "Agent 1":
            payload = _economist_payload()
        elif role == "Agent 3":
            payload = _quant_payload()
        else:
            payload = {"summary": f"completed {role}"}
        if gate:
            payload = {
                "schema_version": "1.0",
                "gate": gate,
                "status": "PASS",
                "generated_at_utc": "2026-12-16T00:00:00Z",
                "run_id": "unit-run",
                "summary": f"completed {role}",
                "metrics": {},
                "thresholds": {},
                "evidence": [{"type": "dataset", "description": f"evidence from {role}"}],
                "blocking_reasons": [],
                "resource_requests": [],
            }
        return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(payload))])


class CheckpointRunnerTests(unittest.TestCase):
    def test_malformed_economist_output_is_rejected_before_data_engineer_runs(self):
        class MalformedEconomistCrew:
            calls = 0

            def __init__(self, agents, tasks, **kwargs):
                pass

            def kickoff(self):
                MalformedEconomistCrew.calls += 1
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw='{"summary":"not enough"}')])

        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", MalformedEconomistCrew):
            result = run_checkpointed_crew(
                agents=agents, tasks=tasks, artifacts_root=Path(directory), run_id="streamlit_bad_economist"
            )
        self.assertEqual(1, MalformedEconomistCrew.calls)
        self.assertEqual("Agent 1", result["failed_agent"])
        self.assertIn("strict agent_payload_v1 validation", result["failure_reason"])

    def test_blocked_data_gate_stops_before_quant_and_requests_manual_data(self):
        class BlockedDataCrew:
            calls = 0

            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                BlockedDataCrew.calls += 1
                if self.agent.role == "Agent 1":
                    payload = _economist_payload()
                else:
                    payload = {
                        "schema_version": "1.0", "gate": "DATA_GATE", "status": "BLOCKED",
                        "generated_at_utc": "2026-12-16T00:00:00Z", "run_id": "unit-run",
                        "summary": "Missing data", "metrics": {}, "thresholds": {}, "evidence": [],
                        "blocking_reasons": ["archive and API unavailable"],
                        "resource_requests": [{"resource": "DGS10", "reason": "missing series", "required_for": "DATA_GATE"}],
                    }
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(payload))])

        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", BlockedDataCrew):
            root = Path(directory)
            result = run_checkpointed_crew(
                agents=agents, tasks=tasks, artifacts_root=root, run_id="streamlit_waiting_data"
            )
            saved = json.loads((root / "streamlit_waiting_data/run_manifest.json").read_text())
            data_checkpoint = json.loads(
                (root / "streamlit_waiting_data/checkpoints/02_data_engineer.json").read_text()
            )
        self.assertEqual(2, BlockedDataCrew.calls)
        self.assertTrue(result["awaiting_data_input"])
        self.assertTrue(saved["awaiting_data_input"])
        self.assertFalse(saved["resume_allowed"])
        self.assertEqual("WAITING_FOR_DATA", data_checkpoint["status"])

    def test_failed_stage_is_saved_and_resume_skips_completed_stage(self):
        FakeCrew.calls = 0
        FakeCrew.fail_once = True
        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", FakeCrew):
            root = Path(directory)
            first = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=root,
                run_id="streamlit_test_run",
            )
            self.assertEqual("FAILED", first["status"])
            self.assertEqual("Agent 2", first["failed_agent"])
            self.assertIn("simulated provider failure", first["failure_reason"])
            self.assertIn("[REDACTED_GROQ_KEY]", first["failure_reason"])
            self.assertNotIn("gsk_abcdefghijklmnopqrstuvwxyz123456", first["failure_reason"])
            self.assertTrue((root / "streamlit_test_run/checkpoints/01_economist.json").exists())
            self.assertEqual("Agent 2", latest_resumable_run(root)["failed_agent"])

            second = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=root,
                resume_run_id="streamlit_test_run",
            )
            self.assertEqual("COMPLETED", second["status"])
            self.assertEqual(9, FakeCrew.calls)
            manifest = json.loads((root / "streamlit_test_run/run_manifest.json").read_text())
            self.assertEqual(8, manifest["last_successful_task"])
            self.assertFalse(manifest["resume_allowed"])

    def test_data_engineer_checkpoint_rejects_wrong_gate_schema(self):
        class WrongDataGateCrew:
            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                if self.agent.role == "Agent 1":
                    payload = _economist_payload()
                else:
                    payload = {
                        "schema_version": "1.0",
                        "gate": "AUDIT_GATE",
                        "status": "PASS",
                        "generated_at_utc": "2026-12-16T00:00:00Z",
                        "run_id": "unit-run",
                        "summary": "Wrong gate for Data Engineer.",
                        "metrics": {},
                        "thresholds": {},
                        "evidence": [{"type": "dataset", "description": "test evidence"}],
                        "blocking_reasons": [],
                        "resource_requests": [],
                    }
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(payload))])

        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", WrongDataGateCrew):
            root = Path(directory)
            result = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=root,
                run_id="streamlit_wrong_data_gate",
            )

            self.assertEqual("FAILED", result["status"])
            self.assertEqual("Agent 2", result["failed_agent"])
            self.assertIn("expected gate DATA_GATE, got AUDIT_GATE", result["failure_reason"])
            failed_checkpoint = json.loads(
                (root / "streamlit_wrong_data_gate/checkpoints/02_data_engineer.json").read_text()
            )
            self.assertEqual("FAILED", failed_checkpoint["status"])

    def test_checkpoint_manifest_does_not_replace_final_manifest_or_input_fingerprint(self):
        FakeCrew.calls = 0
        FakeCrew.fail_once = True
        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", FakeCrew):
            artifacts = Path(directory) / "artifacts"
            input_data = artifacts / "input_data"
            input_data.mkdir(parents=True)
            (input_data / "gold.csv").write_text("date,close\n2026-12-16,4300\n", encoding="utf-8")
            final_run = artifacts / "20261216T010000Z"
            final_run.mkdir()
            final_manifest = final_run / "run_manifest.json"
            final_manifest.write_text('{"overall_status":"IN_PROGRESS"}\n', encoding="utf-8")
            expected_fingerprint = input_fingerprint(artifacts)

            result = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=artifacts / "checkpoints",
                input_artifacts_root=artifacts,
                run_id="20261216T010000Z",
            )

            checkpoint_manifest = json.loads(
                (artifacts / "checkpoints/20261216T010000Z/run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual("FAILED", result["status"])
            self.assertEqual(1, len(result["raw_outputs"]))
            self.assertEqual(expected_fingerprint, checkpoint_manifest["input_fingerprint"])
            self.assertEqual('{"overall_status":"IN_PROGRESS"}\n', final_manifest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
