from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.streamlit_health_monitor import check_once, probe


class _HealthHandler(BaseHTTPRequestHandler):
    healthy = True

    def do_GET(self):  # noqa: N802 - stdlib handler API
        if self.path == "/_stcore/health":
            if self.healthy:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"down")
            return
        if self.path == "/":
            self.send_response(200 if self.healthy else 500)
            self.end_headers()
            self.wfile.write(b"Gold X Quant Lab")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *_args):
        return


class StreamlitHealthMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=5)

    def setUp(self):
        _HealthHandler.healthy = True
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.state = root / "state.json"
        self.log = root / "events.jsonl"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_probe_reports_up_when_health_and_root_are_available(self):
        result = probe(self.url, timeout=2)
        self.assertEqual("UP", result["status"])
        self.assertTrue(result["healthy"])
        self.assertEqual(200, result["health_endpoint"]["status_code"])
        self.assertTrue(result["paper_only"])
        self.assertFalse(result["live_execution_allowed"])

    def test_probe_reports_down_when_streamlit_is_unhealthy(self):
        _HealthHandler.healthy = False
        result = probe(self.url, timeout=2)
        self.assertEqual("DOWN", result["status"])
        self.assertFalse(result["healthy"])
        self.assertTrue(result["errors"])

    def test_alert_is_sent_only_on_state_transition(self):
        args = SimpleNamespace(
            url=self.url,
            timeout=2,
            state_file=str(self.state),
            log_file=str(self.log),
            webhook_url="https://alerts.example.test/webhook",
            notify_initial=False,
        )
        with patch("scripts.streamlit_health_monitor.send_webhook") as send_webhook:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(0, check_once(args))
                self.assertEqual(0, check_once(args))
                _HealthHandler.healthy = False
                self.assertEqual(2, check_once(args))

        send_webhook.assert_called_once()
        transition = send_webhook.call_args.args[2]
        self.assertEqual("UP_TO_DOWN", transition)
        saved = json.loads(self.state.read_text(encoding="utf-8"))
        self.assertEqual("DOWN", saved["status"])
        self.assertEqual(3, len(self.log.read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    unittest.main()
