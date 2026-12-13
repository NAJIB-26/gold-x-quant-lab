from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from monitoring_alerts import evaluate_alerts
from monitoring_freshness import assess_source
from monitoring_models import MonitoringAlert
from monitoring_quality import check_time_series
from monitoring_reporting import build_daily_report, render_markdown
from monitoring_snapshot import build_snapshot
from monitoring_store import MonitoringStore


class MonitoringTests(unittest.TestCase):
    def _snapshot(self, sources=None, components=None):
        return build_snapshot(
            monitoring_run_id="mon_001",
            as_of_utc="2026-12-14T12:00:00+00:00",
            report_date="2026-12-14",
            sources=sources or [{"source_id": "gold", "freshness_status": "FRESH", "age_seconds": 10, "max_age_seconds": 300}],
            components=components or {"pipeline": {"status": "HEALTHY"}, "risk": {"status": "HEALTHY", "metrics": {"risk_state": "ACTIVE"}}},
        )

    def test_future_source_is_invalid_and_blocking(self):
        result = assess_source(
            source_id="gold",
            observed_at_utc="2026-12-14T12:00:00Z",
            source_timestamp="2026-12-14T12:01:00Z",
            max_age_seconds=300,
        )
        self.assertEqual(result.freshness_status, "INVALID")
        snapshot = self._snapshot([result.to_dict()])
        self.assertEqual(snapshot.overall_status, "BLOCKED")
        self.assertEqual(evaluate_alerts(snapshot)[0].severity, "CRITICAL")

    def test_stale_source_is_degraded_not_zero(self):
        result = assess_source(
            source_id="gold",
            observed_at_utc="2026-12-14T12:00:00Z",
            source_timestamp="2026-12-14T10:00:00Z",
            max_age_seconds=300,
        )
        self.assertEqual(result.freshness_status, "STALE")
        self.assertEqual(self._snapshot([result.to_dict()]).overall_status, "DEGRADED")

    def test_quality_rejects_duplicate_and_future_rows(self):
        errors = check_time_series([
            {"timestamp": "2026-12-14T11:00:00Z", "close": 2000},
            {"timestamp": "2026-12-14T11:00:00Z", "close": 2001},
            {"timestamp": "2026-12-14T13:00:00Z", "close": 2002},
        ], "2026-12-14T12:00:00Z")
        self.assertTrue(any("duplicate" in item for item in errors))
        self.assertTrue(any("future" in item for item in errors))

    def test_risk_halt_creates_alert_without_changing_cio(self):
        snapshot = self._snapshot(components={"risk": {"status": "BLOCKED", "metrics": {"risk_state": "HALTED"}}})
        alerts = evaluate_alerts(snapshot)
        self.assertTrue(any(item.category == "RISK" and item.severity == "CRITICAL" for item in alerts))
        self.assertNotIn("cio", snapshot.components)

    def test_report_is_deterministic_and_paper_only(self):
        snapshot = self._snapshot()
        report_a = build_daily_report(snapshot, [])
        report_b = build_daily_report(snapshot, [])
        self.assertEqual(report_a.audit["report_hash"], report_b.audit["report_hash"])
        self.assertTrue(report_a.paper_only)
        self.assertFalse(report_a.live_execution_allowed)
        self.assertIn("Paper only", render_markdown(report_a))

    def test_blocked_report_exposes_limitation(self):
        snapshot = self._snapshot([{"source_id": "gold", "freshness_status": "MISSING"}])
        report = build_daily_report(snapshot, evaluate_alerts(snapshot), limitations=["gold source missing"])
        self.assertEqual(report.status, "BLOCKED")
        self.assertIn("gold source missing", report.limitations)

    def test_store_is_immutable_for_same_run(self):
        snapshot = self._snapshot()
        with tempfile.TemporaryDirectory() as directory:
            store = MonitoringStore(directory)
            store.save_snapshot(snapshot)
            store.save_snapshot(snapshot)
            altered = self._snapshot(components={"pipeline": {"status": "FAILED"}})
            with self.assertRaises(FileExistsError):
                store.save_snapshot(altered)

    def test_alert_id_is_deterministic(self):
        snapshot = self._snapshot([{"source_id": "gold", "freshness_status": "MISSING"}])
        first = evaluate_alerts(snapshot)
        second = evaluate_alerts(snapshot)
        self.assertEqual([a.alert_id for a in first], [a.alert_id for a in second])


if __name__ == "__main__":
    unittest.main()
