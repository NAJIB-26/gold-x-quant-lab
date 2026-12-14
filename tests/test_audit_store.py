import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audit_store import audit_store_status, publish_run


class AuditStoreTests(unittest.TestCase):
    def setUp(self):
        self.keys = (
            "AUDIT_STORE_GITHUB_TOKEN",
            "AUDIT_STORE_GITHUB_REPO",
            "AUDIT_STORE_GITHUB_BRANCH",
            "AUDIT_STORE_GITHUB_ROOT",
        )
        self.original = {key: os.environ.get(key) for key in self.keys}
        for key in self.keys:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self.original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_unconfigured_store_is_explicit_and_does_not_call_network(self):
        with tempfile.TemporaryDirectory() as directory:
            result = publish_run(directory, "run-1")
        self.assertEqual("NOT_CONFIGURED", result["status"])
        self.assertFalse(result["secret_values_exposed"])

    def test_publish_uploads_files_and_completion_marker(self):
        os.environ["AUDIT_STORE_GITHUB_TOKEN"] = "test-token"
        os.environ["AUDIT_STORE_GITHUB_REPO"] = "owner/audit-repo"
        os.environ["AUDIT_STORE_GITHUB_BRANCH"] = "main"
        os.environ["AUDIT_STORE_GITHUB_ROOT"] = "runs"

        class Response:
            status_code = 201
            content = b'{"content": {}}'

            def json(self):
                return {"content": {}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "agent_trace.json").write_text(json.dumps({"run_id": "run-1"}), encoding="utf-8")
            (root / "run_manifest.json").write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
            with patch("audit_store.requests.put", return_value=Response()) as put:
                result = publish_run(root, "run-1")

        self.assertEqual("PUBLISHED", result["status"])
        self.assertIn("agent_trace.json", result["uploaded_files"])
        self.assertEqual(3, put.call_count)
        self.assertTrue(any("PUBLISHED.json" in call.args[0] for call in put.call_args_list))


if __name__ == "__main__":
    unittest.main()
