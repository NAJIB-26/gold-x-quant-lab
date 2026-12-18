import json
import os
import unittest
from unittest.mock import patch

from audit_store import AuditStoreError, archive_access_check

KEYS = (
    "AUDIT_STORE_GITHUB_TOKEN", "AUDIT_STORE_GITHUB_READ_TOKEN", "AUDIT_STORE_GITHUB_REPO",
    "ARCHIVE_STORE_GITHUB_TOKEN", "ARCHIVE_STORE_GITHUB_READ_TOKEN", "ARCHIVE_STORE_GITHUB_REPO",
)


class _Resp:
    def __init__(self, code):
        self.status_code = code
        self.text = ""


class ArchiveAccessCheckTests(unittest.TestCase):
    def setUp(self):
        self.original = {k: os.environ.get(k) for k in KEYS}
        for k in KEYS:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self.original.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _configure(self):
        os.environ["AUDIT_STORE_GITHUB_READ_TOKEN"] = "secret-token-value"
        os.environ["AUDIT_STORE_GITHUB_REPO"] = "owner/repo"

    def test_not_configured(self):
        self.assertEqual("NOT_CONFIGURED", archive_access_check()["reason"])

    def test_status_codes_are_classified(self):
        self._configure()
        for code, reason in ((401, "BAD_TOKEN"), (403, "FORBIDDEN"), (404, "NO_REPO_ACCESS"), (500, "ERROR")):
            with self.subTest(code=code), patch("audit_store._api_request", return_value=_Resp(code)):
                result = archive_access_check()
                self.assertFalse(result["ok"])
                self.assertEqual(reason, result["reason"])

    def test_repo_readable_but_series_missing(self):
        self._configure()
        with patch("audit_store._api_request", return_value=_Resp(200)), patch("audit_store._get_file", return_value=None):
            self.assertEqual("ARCHIVE_EMPTY", archive_access_check()["reason"])

    def test_ok_reports_last_date_and_never_leaks_token(self):
        self._configure()
        manifest = json.dumps({"last_observation_date": "2026-12-16"}).encode()
        with patch("audit_store._api_request", return_value=_Resp(200)), patch("audit_store._get_file", return_value=manifest):
            result = archive_access_check()
        self.assertTrue(result["ok"])
        self.assertEqual("2026-12-16", result["last_observation_date"])
        self.assertNotIn("secret-token-value", json.dumps(result))

    def test_custom_series_check_uses_archive_only_configuration(self):
        os.environ.pop("AUDIT_STORE_GITHUB_READ_TOKEN", None)
        os.environ.pop("AUDIT_STORE_GITHUB_REPO", None)
        os.environ["ARCHIVE_STORE_GITHUB_READ_TOKEN"] = "archive-read-token"
        os.environ["ARCHIVE_STORE_GITHUB_REPO"] = "owner/market-data"
        manifest = json.dumps({"last_observation_date": "2026-12-16"}).encode()
        with patch("audit_store._api_request", return_value=_Resp(200)), patch(
            "audit_store._get_file", return_value=manifest
        ) as get_file:
            result = archive_access_check("DGS2")
        self.assertTrue(result["ok"])
        self.assertEqual("DGS2", result["series_id"])
        self.assertEqual("verified-market-data/DGS2.manifest.json", get_file.call_args.args[0])

    def test_network_failure(self):
        self._configure()
        with patch("audit_store._api_request", side_effect=AuditStoreError("GitHub archive request failed: ConnectionError")):
            self.assertEqual("NETWORK", archive_access_check()["reason"])


if __name__ == "__main__":
    unittest.main()
