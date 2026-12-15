from __future__ import annotations

import contextlib
import base64
import hashlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.streamlit_health_monitor import WS_GUID, check_once, probe, websocket_handshake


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


class _CloudLikeHandler(BaseHTTPRequestHandler):
    """Mimics Streamlit Community Cloud: HTML at health and a fake WS upgrade."""

    backend_running = False

    def _send_app_status(self):
        status = 5 if self.backend_running else 12
        payload = json.dumps({"platformStatus": 0, "status": status}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802 - stdlib handler API
        if self.path == "/api/v2/app/status":
            self._send_app_status()
            return
        if self.path == "/_stcore/stream":
            if self.backend_running:
                key = self.headers.get("Sec-WebSocket-Key", "")
                accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.send_header("Sec-WebSocket-Protocol", "streamlit")
                self.end_headers()
            else:
                self.send_response(101, "Switching Protocols")
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", "9782")
                self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"<!doctype html><html><body>shell</body></html>")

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


class CloudProxyProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _CloudLikeHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=5)

    def setUp(self):
        _CloudLikeHandler.backend_running = False

    def test_fake_upgrade_with_html_health_is_down(self):
        # Real Cloud behaviour when the backend is stopped: HTTP 101 + HTML,
        # no Sec-WebSocket-Accept, and the health path serves the SPA shell.
        result = probe(self.url, timeout=2)
        self.assertEqual("DOWN", result["status"])
        self.assertFalse(result["websocket"]["ok"])
        self.assertIn("fake upgrade", result["websocket"]["reason"])

    def test_valid_websocket_accept_is_up_even_when_health_serves_html(self):
        _CloudLikeHandler.backend_running = True
        result = probe(self.url, timeout=2)
        self.assertEqual("UP", result["status"])
        self.assertTrue(result["websocket"]["ok"])
        self.assertEqual(101, result["websocket"]["status_code"])

    def test_wake_attempts_recover_after_backend_starts(self):
        def start_backend(_seconds):
            _CloudLikeHandler.backend_running = True

        with patch("scripts.streamlit_health_monitor.time.sleep", side_effect=start_backend):
            result = probe(self.url, timeout=2, wake_attempts=2, wake_interval=0)
        self.assertEqual("UP", result["status"])
        self.assertEqual(1, result["wake_attempts"])

    def test_cloud_app_status_is_reported_separately(self):
        _CloudLikeHandler.backend_running = True
        result = probe(self.url, timeout=2)
        self.assertEqual("UP", result["status"])
        self.assertEqual(5, result["cloud_app_status"]["app_status"])

    def test_handshake_rejects_missing_accept_header(self):
        handshake = websocket_handshake(self.url, timeout=2)
        self.assertFalse(handshake["ok"])


if __name__ == "__main__":
    unittest.main()
