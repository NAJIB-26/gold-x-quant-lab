from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from monitoring_readers import collect_artifact_components, read_paper_execution
from paper_execution_metrics import summarize_run


class MonitoringReaderTests(unittest.TestCase):
    def test_missing_artifacts_are_explicit_not_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            sources, components, limitations = collect_artifact_components(directory, as_of_utc="2026-12-14T12:00:00Z")
        self.assertEqual(sources[0]["freshness_status"], "MISSING")
        self.assertEqual(components["paper_execution"]["status"], "NOT_RUN")
        self.assertTrue(any("missing" in item for item in limitations))

    def test_reads_execution_output_and_daily_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper_execution_result.json"
            path.write_text(json.dumps({
                "results": [
                    {"signal": {"signal_id": "a"}, "settlement": {"status": "EXECUTED", "net_return_pct": 1.0}},
                    {"signal_id": "b", "status": "BLOCKED"},
                    {"signal_id": "c", "settlement": {"status": "INSUFFICIENT_DATA"}},
                    {"signal_id": "d", "status": "DUPLICATE"},
                ],
                "ledger_errors": [], "paper_only": True, "live_execution_allowed": False,
            }), encoding="utf-8")
            component, limitations = read_paper_execution(Path(directory))
        self.assertFalse(limitations)
        self.assertEqual(component["status"], "HEALTHY")
        self.assertEqual(component["metrics"]["accepted_count"], 1)
        self.assertEqual(component["metrics"]["blocked_count"], 1)
        self.assertEqual(component["metrics"]["insufficient_data_count"], 1)
        self.assertEqual(component["metrics"]["duplicate_count"], 1)

    def test_metrics_never_claim_live_execution(self):
        metrics = summarize_run({"results": [], "ledger_errors": [], "paper_only": True, "live_execution_allowed": False})
        self.assertTrue(metrics["paper_only"])
        self.assertFalse(metrics["live_execution_allowed"])


if __name__ == "__main__":
    unittest.main()
