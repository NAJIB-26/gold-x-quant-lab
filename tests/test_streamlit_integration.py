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
    ENV_KEYS = (
        "LLM_PROVIDER_ORDER",
        "OPENROUTER_API_KEY",
        "MODEL_OPENROUTER",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "MODEL_GEMINI",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "MODEL_GROQ",
        "CEREBRAS_API_KEY",
        "MODEL_CEREBRAS",
        "FCC_API_KEY",
        "MODEL_FCC",
        "OLLAMA_API_KEY",
        "MODEL_OLLAMA",
        "FRED_API_KEY",
        "TWELVE_DATA_API_KEY",
        "AUDIT_STORE_GITHUB_TOKEN",
        "AUDIT_STORE_GITHUB_READ_TOKEN",
        "AUDIT_STORE_GITHUB_REPO",
        "AUDIT_STORE_GITHUB_BRANCH",
        "AUDIT_STORE_MARKET_DATA_ROOT",
        "MARKET_DATA_ARCHIVE_MODE",
        # The quant-lab workflow runs the unit tests with these set; without clearing them the
        # app reads the real private archive instead of the test fixtures.
        "AUDIT_STORE_GITHUB_ROOT",
        "AUDIT_STORE_GITHUB_API",
        "ARCHIVE_STORE_GITHUB_TOKEN",
        "ARCHIVE_STORE_GITHUB_READ_TOKEN",
        "ARCHIVE_STORE_GITHUB_REPO",
        "ARCHIVE_STORE_GITHUB_BRANCH",
        "ARCHIVE_STORE_MARKET_DATA_ROOT",
        "ARCHIVE_STORE_GITHUB_API",
    )

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir.name)
        self.original_env = {key: os.environ.get(key) for key in self.ENV_KEYS}
        for key in self.ENV_KEYS:
            os.environ.pop(key, None)
        os.environ["GOLD_X_QUANT_ARTIFACTS_ROOT"] = str(Path(self.temp_dir.name) / "artifacts")

    def tearDown(self) -> None:
        os.chdir(self.original_cwd)
        os.environ.pop("GOLD_X_QUANT_ARTIFACTS_ROOT", None)
        for key, value in self.original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.temp_dir.cleanup()

    def _run_app(self) -> AppTest:
        return AppTest.from_file(str(APP), default_timeout=45).run()

    def test_all_tabs_load_without_exceptions(self):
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
                "Price Forecasts",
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

    def test_preflight_provider_diagnostic_is_visible_without_secret_values(self):
        app = self._run_app()

        self.assertEqual([], list(app.exception))
        self.assertEqual(2, len(app.dataframe))
        market_rows = app.dataframe[0].value.to_dict("records")
        self.assertEqual({"DFII10", "DGS10", "DGS2", "T10YIE"}, {row["FRED ID"] for row in market_rows})
        rows = app.dataframe[1].value.to_dict("records")
        self.assertEqual(["groq", "gemini", "openrouter"], [row["المزود"] for row in rows])
        for row in rows:
            self.assertEqual("مفقود", row["المفتاح"])
            self.assertIn("مفقود", row["حالة الفحص"])
        self.assertIn("لا تُعرض قيمة المفتاح", rows[-1]["السبب / الإجراء التالي"])
        self.assertTrue(
            any("لا يتحقق من صلاحية المفتاح" in item.value for item in app.caption)
        )

    def test_preflight_displays_non_chat_model_diagnostic_and_next_step(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq"
        os.environ["GROQ_API_KEY"] = "test-groq-secret"
        os.environ["MODEL_GROQ"] = "whisper-large-v3"

        app = self._run_app()

        self.assertEqual([], list(app.exception))
        rows = app.dataframe[1].value.to_dict("records")
        self.assertEqual("groq", rows[0]["المزود"])
        self.assertEqual("النموذج ليس نموذج محادثة", rows[0]["حالة الفحص"])
        self.assertIn("اختر نموذج محادثة", rows[0]["السبب / الإجراء التالي"])
        self.assertNotIn("test-groq-secret", str(rows))

    def test_homepage_displays_saved_gold_and_fred_values(self):
        data_dir = Path(self.temp_dir.name) / "artifacts" / "input_data"
        data_dir.mkdir(parents=True)
        (data_dir / "XAU_USD.csv").write_text(
            "datetime,close\n2026-12-15,4321.5\n", encoding="utf-8"
        )
        for series_id in ("DFII10", "DGS10", "DGS2", "T10YIE"):
            (data_dir / f"{series_id}.csv").write_text(
                "date,value\n2026-12-15,4.25\n", encoding="utf-8"
            )

        app = self._run_app()

        self.assertEqual([], list(app.exception))
        metric_text = " ".join(str(metric.value) for metric in app.metric)
        self.assertIn("$4,321.50", metric_text)
        self.assertEqual(4, metric_text.count("4.250%"))
        self.assertNotIn("غير متاح", metric_text)
        self.assertEqual(4, len(app.get("plotly_chart")))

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


class FailureSplitTests(unittest.TestCase):
    def test_valid_gate_outcomes_are_not_reported_as_contract_failures(self):
        import app
        contract, outcomes = app._split_failures([
            {"agent": "Risk", "stage": 6, "decision": "FAIL", "reasons": ["x"], "summary": "s"},
            {"agent": "Quant", "stage": 3, "decision": "UNSTRUCTURED_OUTPUT", "reasons": ["y"], "summary": "s"},
        ])
        self.assertEqual(["Quant"], [item["agent"] for item in contract])
        self.assertEqual(["Risk"], [item["agent"] for item in outcomes])
