import json
import base64
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audit_store import (
    AuditStoreError,
    append_verified_market_series,
    audit_store_status,
    _commit_files,
    _headers,
    _response_error,
    publish_run,
    read_verified_market_series,
)


class AuditStoreTests(unittest.TestCase):
    def setUp(self):
        self.keys = (
            "AUDIT_STORE_GITHUB_TOKEN",
            "AUDIT_STORE_GITHUB_READ_TOKEN",
            "AUDIT_STORE_GITHUB_REPO",
            "AUDIT_STORE_GITHUB_BRANCH",
            "AUDIT_STORE_GITHUB_ROOT",
            "AUDIT_STORE_MARKET_DATA_ROOT",
            "ARCHIVE_STORE_GITHUB_TOKEN",
            "ARCHIVE_STORE_GITHUB_READ_TOKEN",
            "ARCHIVE_STORE_GITHUB_REPO",
            "ARCHIVE_STORE_GITHUB_BRANCH",
            "ARCHIVE_STORE_MARKET_DATA_ROOT",
        )
        self.original = {key: os.environ.get(key) for key in self.keys}
        for key in self.keys:
            os.environ.pop(key, None)
        self.remote_files: dict[str, bytes] = {}
        self.store_get = patch(
            "audit_store._get_file",
            side_effect=lambda path: self.remote_files.get(path),
        )
        self.store_commit = patch(
            "audit_store._commit_files",
            side_effect=lambda files, message: self.remote_files.update(files),
        )
        self.store_get.start()
        self.store_commit.start()
        self.addCleanup(self.store_get.stop)
        self.addCleanup(self.store_commit.stop)

    def tearDown(self):
        for key, value in self.original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def configure(self):
        os.environ["AUDIT_STORE_GITHUB_TOKEN"] = "test-token"
        os.environ["AUDIT_STORE_GITHUB_REPO"] = "owner/audit-repo"
        os.environ["AUDIT_STORE_GITHUB_BRANCH"] = "main"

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

    def test_market_archive_initializes_csv_and_manifest(self):
        self.configure()
        result = append_verified_market_series(
            "DFII10",
            [
                {"date": "2025-01-03", "value": "1.8"},
                {"date": "2025-01-02", "value": "1.7"},
            ],
            source="FRED:DFII10",
            date_column="date",
            fetched_at="2025-01-04T01:00:00+00:00",
        )

        self.assertEqual("UPDATED", result["status"])
        self.assertEqual(2, result["appended_rows"])
        self.assertEqual("verified-market-data/DFII10.csv", result["archive_path"])
        csv_bytes, manifest = read_verified_market_series("DFII10")
        self.assertEqual(b"date,value\n2025-01-02,1.7\n2025-01-03,1.8\n", csv_bytes)
        self.assertEqual(2, manifest["row_count"])
        self.assertEqual("2025-01-03", manifest["last_observation_date"])
        self.assertEqual("FRED:DFII10", manifest["source"])

    def test_archive_can_use_independent_repository_and_write_token(self):
        os.environ["ARCHIVE_STORE_GITHUB_TOKEN"] = "archive-write-token"
        os.environ["ARCHIVE_STORE_GITHUB_REPO"] = "owner/market-archive"
        os.environ["ARCHIVE_STORE_GITHUB_BRANCH"] = "archive"

        result = append_verified_market_series(
            "DGS2", [{"date": "2025-01-02", "value": "4.1"}],
            source="FRED:DGS2", date_column="date",
        )

        self.assertEqual("UPDATED", result["status"])
        self.assertEqual("owner/market-archive", result["repository"])
        self.assertFalse(audit_store_status()["configured"])

    def test_archive_specific_token_is_not_shadowed_by_legacy_read_token(self):
        os.environ["ARCHIVE_STORE_GITHUB_TOKEN"] = "new-archive-token"
        os.environ["AUDIT_STORE_GITHUB_READ_TOKEN"] = "stale-legacy-token"

        self.assertEqual(
            "Bearer new-archive-token",
            _headers(archive=True)["Authorization"],
        )

    def test_http_error_does_not_echo_response_body(self):
        class Response:
            status_code = 404
            text = "private diagnostic with a sensitive token"

        error = _response_error(Response(), "read file")
        self.assertIn("HTTP 404", str(error))
        self.assertNotIn("sensitive token", str(error))

    def test_append_skips_existing_dates_and_preserves_old_csv_bytes(self):
        self.configure()
        first = append_verified_market_series(
            "DGS10",
            [{"date": "2025-01-02", "value": "4.25"}, {"date": "2025-01-03", "value": "4.20"}],
            source="FRED:DGS10",
            date_column="date",
        )
        original = self.remote_files[first["archive_path"]]

        result = append_verified_market_series(
            "DGS10",
            [
                {"date": "2025-01-03", "value": "4.19"},
                {"date": "2025-01-04", "value": "4.18"},
            ],
            source="FRED:DGS10",
            date_column="date",
        )
        updated = self.remote_files[first["archive_path"]]

        self.assertEqual(1, result["appended_rows"])
        self.assertEqual(1, result["skipped_overlap_rows"])
        self.assertTrue(updated.startswith(original))
        self.assertEqual(
            b"date,value\n2025-01-02,4.25\n2025-01-03,4.20\n2025-01-04,4.18\n",
            updated,
        )
        _, manifest = read_verified_market_series("DGS10")
        self.assertEqual(3, manifest["row_count"])

    def test_append_repairs_missing_final_csv_newline(self):
        self.configure()
        first = append_verified_market_series(
            "DGS10", [{"date": "2025-01-02", "value": "4.25"}],
            source="FRED:DGS10", date_column="date",
        )
        csv_path = first["archive_path"]
        manifest_path = first["manifest_path"]
        truncated_csv = self.remote_files[csv_path].rstrip(b"\n")
        manifest = json.loads(self.remote_files[manifest_path].decode("utf-8"))
        manifest["sha256"] = hashlib.sha256(truncated_csv).hexdigest()
        self.remote_files[csv_path] = truncated_csv
        self.remote_files[manifest_path] = (json.dumps(manifest) + "\n").encode("utf-8")

        append_verified_market_series(
            "DGS10", [{"date": "2025-01-03", "value": "4.20"}],
            source="FRED:DGS10", date_column="date",
        )

        self.assertEqual(
            b"date,value\n2025-01-02,4.25\n2025-01-03,4.20\n",
            self.remote_files[csv_path],
        )

    def test_overlap_only_is_idempotent_and_does_not_create_commit(self):
        self.configure()
        first = append_verified_market_series(
            "T10YIE", [{"date": "2025-01-02", "value": "2.1"}],
            source="FRED:T10YIE", date_column="date",
        )
        files_before = dict(self.remote_files)
        result = append_verified_market_series(
            "T10YIE", [{"date": "2025-01-02", "value": "2.0"}],
            source="FRED:T10YIE", date_column="date",
        )
        self.assertEqual("NO_NEW_DATA", result["status"])
        self.assertEqual(1, result["skipped_overlap_rows"])
        self.assertEqual(files_before, self.remote_files)
        self.assertIn(first["archive_path"], self.remote_files)

    def test_duplicate_or_missing_new_observation_fails_before_commit(self):
        self.configure()
        with self.assertRaises(ValueError):
            append_verified_market_series(
                "XAU_USD",
                [{"datetime": "2025-01-02", "close": "2650"}, {"datetime": "2025-01-02", "close": "2651"}],
                source="Twelve Data:XAU/USD",
                date_column="datetime",
            )
        with self.assertRaises(ValueError):
            append_verified_market_series(
                "XAU_USD", [{"datetime": "2025-01-02", "close": ""}],
                source="Twelve Data:XAU/USD", date_column="datetime",
            )
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            append_verified_market_series(
                "XAU_USD", [{"datetime": "2025-01-02", "close": "not-a-price"}],
                source="Twelve Data:XAU/USD", date_column="datetime",
            )
        self.assertEqual({}, self.remote_files)

    def test_corrupt_archive_fails_closed(self):
        self.configure()
        result = append_verified_market_series(
            "DGS2", [{"date": "2025-01-02", "value": "4.1"}],
            source="FRED:DGS2", date_column="date",
        )
        self.remote_files[result["archive_path"]] += b"2025-01-03,4.0\n"
        with self.assertRaisesRegex(AuditStoreError, "checksum mismatch"):
            read_verified_market_series("DGS2")

    def test_incomplete_csv_manifest_pair_fails_closed(self):
        self.configure()
        self.remote_files["verified-market-data/DFII10.csv"] = b"date,value\n"
        with self.assertRaisesRegex(AuditStoreError, "pair is missing"):
            read_verified_market_series("DFII10")

    def test_archive_can_be_read_with_read_only_token(self):
        os.environ["AUDIT_STORE_GITHUB_READ_TOKEN"] = "read-only-token"
        os.environ["AUDIT_STORE_GITHUB_REPO"] = "owner/audit-repo"
        csv_bytes = b"date,value\n2025-01-02,4.1\n"
        manifest = {
            "schema_version": 1,
            "series_id": "DGS2",
            "date_column": "date",
            "columns": ["date", "value"],
            "row_count": 1,
            "sha256": hashlib.sha256(csv_bytes).hexdigest(),
            "validation": {"status": "PASS"},
        }
        bodies = [csv_bytes, (json.dumps(manifest) + "\n").encode("utf-8")]
        self.store_get.stop()

        class Response:
            status_code = 200
            text = ""

            def __init__(self, content):
                self.content = content
                self.payload = {
                    "encoding": "base64",
                    "content": base64.b64encode(content).decode("ascii"),
                }

            def json(self):
                return self.payload

        with patch("audit_store.requests.request", side_effect=[Response(bodies[0]), Response(bodies[1])]) as request:
            actual_csv, actual_manifest = read_verified_market_series("DGS2")

        self.assertEqual(csv_bytes, actual_csv)
        self.assertEqual("PASS", actual_manifest["validation"]["status"])
        self.assertEqual("Bearer read-only-token", request.call_args_list[0].kwargs["headers"]["Authorization"])

    def test_atomic_commit_initializes_main_in_an_empty_repository(self):
        self.configure()

        class Response:
            def __init__(self, status_code, payload=None):
                self.status_code = status_code
                self.payload = payload or {}
                self.text = json.dumps(self.payload)

            def json(self):
                return self.payload

        responses = [
            Response(409, {"message": "Git Repository is empty."}),
            Response(201, {"commit": {"sha": "seed-commit"}}),
            Response(200, {"object": {"sha": "seed-commit"}}),
            Response(200, {"tree": {"sha": "seed-tree"}}),
            Response(201, {"sha": "blob-csv"}),
            Response(201, {"sha": "blob-manifest"}),
            Response(201, {"sha": "tree-sha"}),
            Response(201, {"sha": "commit-sha"}),
            Response(200, {"ref": "refs/heads/main"}),
        ]
        with patch("audit_store._api_request", side_effect=responses) as request:
            _commit_files(
                {
                    "verified-market-data/DFII10.csv": b"date,value\n",
                    "verified-market-data/DFII10.manifest.json": b"{}\n",
                },
                "data: initialize market archive",
            )

        self.assertEqual(9, request.call_count)
        self.assertEqual("PUT", request.call_args_list[1].args[0])
        self.assertEqual("contents/verified-market-data/README.md", request.call_args_list[1].args[1])
        self.assertEqual("main", request.call_args_list[1].kwargs["payload"]["branch"])
        self.assertEqual("PATCH", request.call_args_list[-1].args[0])
        self.assertEqual("git/refs/heads/main", request.call_args_list[-1].args[1])


if __name__ == "__main__":
    unittest.main()
