import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from data_gate import MAX_STALENESS_DAYS, build_data_gate
from tests.test_checkpoint_runner import write_datasets


class DataGateTests(unittest.TestCase):
    def build(self, root: Path, **kwargs):
        return build_data_gate(root / "input_data", "run-1", **kwargs)

    def test_all_datasets_present_passes_with_evidence_per_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_datasets(root)
            gate = self.build(root)
        self.assertEqual("PASS", gate.status)
        self.assertEqual(5, len(gate.evidence))
        self.assertTrue(all(item.sha256 for item in gate.evidence))
        self.assertEqual("VERIFIED_ARCHIVE", gate.metrics["DGS2"]["source_class"])

    def test_empty_input_dir_is_blocked_with_a_request_per_series(self):
        with tempfile.TemporaryDirectory() as d:
            gate = self.build(Path(d))
        self.assertEqual("BLOCKED", gate.status)
        self.assertEqual({"DFII10", "DGS10", "DGS2", "T10YIE", "XAU_USD"},
                         {r.resource for r in gate.resource_requests})

    def test_stale_data_is_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_datasets(root)
            far_future = date.today() + timedelta(days=MAX_STALENESS_DAYS + 5)
            gate = self.build(root, reference_date=far_future)
        self.assertEqual("BLOCKED", gate.status)
        self.assertIn("days old", gate.blocking_reasons[0])

    def test_tampered_file_fails_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_datasets(root)
            path = root / "input_data" / "DGS10.csv"
            path.write_text(path.read_text().replace("1.0", "9.0", 1), encoding="utf-8")
            gate = self.build(root)
        self.assertEqual("BLOCKED", gate.status)
        self.assertIn("checksum", " ".join(gate.blocking_reasons))

    def test_user_provided_source_class_is_carried_not_relabelled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_datasets(root)
            manifest_path = root / "input_data" / "DGS2.manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest.update({"source_class": "USER_PROVIDED", "source": "operator upload"})
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            gate = self.build(root)
        self.assertEqual("PASS", gate.status)
        self.assertEqual("USER_PROVIDED", gate.metrics["DGS2"]["source_class"])


if __name__ == "__main__":
    unittest.main()


class EvidenceTypePromptTests(unittest.TestCase):
    def test_gate_prompt_lists_allowed_evidence_types(self):
        import tasks
        for name in ("file", "metric", "tool_result", "dataset", "code_reference"):
            self.assertIn(f'"{name}"', tasks.JSON_RULES)
