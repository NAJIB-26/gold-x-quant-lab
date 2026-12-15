import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from checkpoint_runner import AGENT_KEYS, latest_resumable_run, run_checkpointed_crew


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
        payload = {
            "status": "PASS",
            "summary": f"completed {role}",
            "evidence": [{"description": f"evidence from {role}"}],
            "metrics": {},
            "blocking_reasons": [],
            "resource_requests": [],
        }
        return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(payload))])


class CheckpointRunnerTests(unittest.TestCase):
    def test_failed_stage_is_saved_and_resume_skips_completed_stage(self):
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


if __name__ == "__main__":
    unittest.main()
