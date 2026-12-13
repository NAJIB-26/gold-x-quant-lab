import json
import tempfile
import unittest
from pathlib import Path

from storage import QuantLabArchive


class StorageTests(unittest.TestCase):
    def test_save_and_retrieve_matching_experience(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = QuantLabArchive(directory)
            path = archive.save_run(
                "20261213T000000Z",
                {
                    "hypothesis": "real yields and gold momentum",
                    "decision": "NO_GO",
                    "summary": "blocked by missing vintage data",
                },
            )
            self.assertTrue(path.exists())
            matches = archive.get_previous_experiences(["gold", "yields"])
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["decision"], "NO_GO")

    def test_corrupt_record_does_not_break_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = QuantLabArchive(directory)
            corrupt = Path(directory) / "bad" / "result.json"
            corrupt.parent.mkdir()
            corrupt.write_text("{not-json", encoding="utf-8")
            self.assertEqual(archive.get_previous_experiences(["gold"]), [])

    def test_payload_is_json_serializable(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = QuantLabArchive(directory)
            path = archive.save_run("safe-id", {"summary": "ok"})
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["run_id"], "safe-id")


if __name__ == "__main__":
    unittest.main()
