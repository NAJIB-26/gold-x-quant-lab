from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"


class StreamlitDashboardIntegrationTests(unittest.TestCase):
    PROVIDER_KEYS = (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "CEREBRAS_API_KEY",
        "FCC_API_KEY",
        "OLLAMA_API_KEY",
        "FRED_API_KEY",
        "TWELVE_DATA_API_KEY",
    )

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir.name)
        for key in self.PROVIDER_KEYS:
            os.environ.pop(key, None)
        os.environ["GOLD_X_QUANT_ARTIFACTS_ROOT"] = str(Path(self.temp_dir.name) / "artifacts")

    def tearDown(self) -> None:
        os.chdir(self.original_cwd)
        os.environ.pop("GOLD_X_QUANT_ARTIFACTS_ROOT", None)
        self.temp_dir.cleanup()

    def _run_app(self) -> AppTest:
        return AppTest.from_file(str(APP), default_timeout=45).run()

    def test_all_six_tabs_load_without_exceptions(self):
        app = self._run_app()

        self.assertEqual([], list(app.exception))
        self.assertEqual(
            [
                "Agent audit trail",
                "Experimental Signals",
                "Collaboration plan",
                "Model & Decision Controls",
                "Monitoring & Daily Reporting",
                "Operator Console",
            ],
            [tab.label for tab in app.tabs],
        )

    def test_each_tab_exposes_its_primary_contract(self):
        app = self._run_app()

        self.assertIn("Agent decisions and handoffs", app.tabs[0].subheader[0].value)
        self.assertIn("Experimental Signals", app.tabs[1].subheader[0].value)
        self.assertIn("Structured collaboration contract", app.tabs[2].subheader[0].value)
        self.assertIn("Model & Decision Controls", app.tabs[3].subheader[0].value)
        self.assertIn("Monitoring & Daily Reporting", app.tabs[4].subheader[0].value)
        self.assertIn("Operator Console", app.tabs[5].subheader[0].value)
        self.assertEqual(
            ["Build safe monitoring snapshot", "Refresh Actions status"],
            [button.label for button in app.tabs[5].button],
        )

    def test_operator_console_builds_isolated_blocked_report(self):
        app = self._run_app()
        snapshot_button = next(
            button for button in app.tabs[5].button if button.label == "Build safe monitoring snapshot"
        )

        app = snapshot_button.click().run()

        self.assertEqual([], list(app.exception))
        reports = sorted(
            Path(self.temp_dir.name).glob(
                "artifacts/monitoring/operator_runs/**/daily_report.json"
            )
        )
        self.assertEqual(1, len(reports))
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        self.assertEqual("BLOCKED", report["status"])
        self.assertTrue(report["paper_only"])
        self.assertFalse(report["live_execution_allowed"])

    def test_operator_console_safety_contract_is_visible(self):
        app = self._run_app()
        operator_tab_text = "\n".join(
            str(element.value)
            for collection in (app.tabs[5].caption, app.tabs[5].warning, app.tabs[5].markdown)
            for element in collection
            if hasattr(element, "value")
        )
        operator_policy = "\n".join(str(element.value) for element in app.tabs[5].json)

        self.assertIn("لا يشغل هذا التبويب CrewAI", operator_tab_text)
        self.assertIn("paper_only", operator_policy)
        self.assertIn("live_execution_allowed", operator_policy)


if __name__ == "__main__":
    unittest.main()
