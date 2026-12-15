"""Monitor a Streamlit deployment and emit edge-triggered webhook alerts.

The monitor is deliberately independent from CrewAI, trading, and CIO gates.
It checks three signals, writes a small JSONL audit log, and can run once (CI)
or continuously (local/service):

1. Streamlit Community Cloud's ``/api/v2/app/status`` state when available.
2. ``/_stcore/health`` returning ``ok`` (self-hosted Streamlit).
3. A real WebSocket handshake on ``/_stcore/stream`` whose
   ``Sec-WebSocket-Accept`` header matches RFC 6455. Streamlit Community Cloud's
   proxy answers ``101`` with a static HTML page (no accept header) whenever the
   app backend is stopped, so the status code alone is not trustworthy.
4. The application root, used only to establish the Cloud session cookie and to
   trigger a wake-up of a sleeping app.

Optional ``--wake-attempts`` re-checks the app after touching its root URL, so a
sleeping free-plan app is woken and reported ``UP`` instead of ``DOWN``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.cookiejar
import json
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


HEALTH_PATH = "/_stcore/health"
STREAM_PATH = "/_stcore/stream"
APP_STATUS_PATH = "/api/v2/app/status"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
USER_AGENT = "gold-x-quant-lab-health-monitor/2.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalise_url(value: str) -> str:
    return value.rstrip("/")


def build_opener() -> tuple[urllib.request.OpenerDirector, http.cookiejar.CookieJar]:
    """Opener that follows the Cloud auth redirect and keeps the session cookie."""
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar)), jar


def cookie_header(jar: http.cookiejar.CookieJar) -> str:
    return "; ".join(f"{cookie.name}={cookie.value}" for cookie in jar)


def fetch(opener: urllib.request.OpenerDirector, url: str, timeout: float) -> tuple[int, str, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(4096).decode("utf-8", errors="replace")
            return response.status, body, None
    except urllib.error.HTTPError as exc:
        body = exc.read(4096).decode("utf-8", errors="replace")
        return exc.code, body, f"HTTP {exc.code}"
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return 0, "", f"{type(exc).__name__}: {exc}"


def get_json(url: str, timeout: float) -> tuple[int, str, str | None]:
    """Backwards-compatible single request without a cookie session."""
    opener, _ = build_opener()
    return fetch(opener, url, timeout)


def websocket_handshake(base_url: str, timeout: float, cookies: str = "") -> dict[str, Any]:
    """Perform a minimal RFC 6455 handshake and validate the accept header."""
    parsed = urlparse(base_url)
    secure = parsed.scheme == "https"
    host = parsed.hostname or ""
    port = parsed.port or (443 if secure else 80)
    key = base64.b64encode(os.urandom(16)).decode()
    expected_accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
    lines = [
        f"GET {STREAM_PATH} HTTP/1.1",
        f"Host: {parsed.netloc}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Version: 13",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Protocol: streamlit",
        f"Origin: {parsed.scheme}://{parsed.netloc}",
        f"User-Agent: {USER_AGENT}",
    ]
    if cookies:
        lines.append(f"Cookie: {cookies}")
    request = ("\r\n".join(lines) + "\r\n\r\n").encode()
    result: dict[str, Any] = {"ok": False, "status_code": None, "reason": ""}
    connection = None
    try:
        raw = socket.create_connection((host, port), timeout=timeout)
        connection = ssl.create_default_context().wrap_socket(raw, server_hostname=host) if secure else raw
        connection.sendall(request)
        data = b""
        deadline = time.monotonic() + timeout
        while b"\r\n\r\n" not in data and time.monotonic() < deadline:
            chunk = connection.recv(4096)
            if not chunk:
                break
            data += chunk
    except (OSError, ssl.SSLError, TimeoutError) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass

    head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1", "replace")
    header_lines = head.split("\r\n")
    parts = header_lines[0].split() if header_lines else []
    result["status_code"] = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    headers = {}
    for line in header_lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    if result["status_code"] != 101:
        result["reason"] = f"HTTP {result['status_code']}"
        return result
    accept = headers.get("sec-websocket-accept", "")
    if accept != expected_accept:
        # Community Cloud proxy: "101 Switching Protocols" + text/html + no accept.
        result["reason"] = "fake upgrade (static HTML instead of the Streamlit protocol)"
        return result
    result["ok"] = True
    return result


def probe(
    base_url: str,
    timeout: float,
    *,
    wake_attempts: int = 0,
    wake_interval: float = 10.0,
) -> dict[str, Any]:
    base_url = normalise_url(base_url)
    opener, jar = build_opener()
    root_status, _, root_error = fetch(opener, base_url + "/", timeout)
    cookies = cookie_header(jar)
    websocket = websocket_handshake(base_url, timeout, cookies)
    health_status, health_body, health_error = fetch(opener, base_url + HEALTH_PATH, timeout)
    cloud_status_code, cloud_status_body, cloud_status_error = fetch(
        opener, base_url + APP_STATUS_PATH, timeout
    )
    try:
        cloud_status_payload = json.loads(cloud_status_body) if cloud_status_code == 200 else {}
    except json.JSONDecodeError:
        cloud_status_payload = {}
    cloud_running = (
        isinstance(cloud_status_payload, dict)
        and cloud_status_payload.get("platformStatus") == 0
        and cloud_status_payload.get("status") == 5
    )

    def healthy() -> bool:
        # Community Cloud's anonymous proxy can fake an HTTP 101 even when its
        # app is running, so use its status API as the authoritative signal.
        # Self-hosted deployments do not expose that API and use native signals.
        service_ok = cloud_running if cloud_status_payload else (
            websocket["ok"] or health_body.strip().lower() == "ok"
        )
        return service_ok and root_status < 500

    attempts = 0
    while not healthy() and attempts < max(0, wake_attempts):
        attempts += 1
        time.sleep(max(0.0, wake_interval))
        root_status, _, root_error = fetch(opener, base_url + "/", timeout)
        cookies = cookie_header(jar)
        websocket = websocket_handshake(base_url, timeout, cookies)
        health_status, health_body, health_error = fetch(opener, base_url + HEALTH_PATH, timeout)
        cloud_status_code, cloud_status_body, cloud_status_error = fetch(
            opener, base_url + APP_STATUS_PATH, timeout
        )
        try:
            cloud_status_payload = json.loads(cloud_status_body) if cloud_status_code == 200 else {}
        except json.JSONDecodeError:
            cloud_status_payload = {}
        cloud_running = (
            isinstance(cloud_status_payload, dict)
            and cloud_status_payload.get("platformStatus") == 0
            and cloud_status_payload.get("status") == 5
        )

    is_healthy = healthy()
    errors = [item for item in (root_error, health_error) if item]
    if cloud_status_payload:
        if not cloud_running:
            errors.append(
                "Streamlit Cloud app status is not running "
                f"(platformStatus={cloud_status_payload.get('platformStatus')}, "
                f"status={cloud_status_payload.get('status')})"
            )
    elif not websocket["ok"] and health_body.strip().lower() != "ok":
        errors.append(websocket.get("reason") or cloud_status_error or "no healthy Streamlit signal")
    if root_status >= 500:
        errors.append(f"application root returned HTTP {root_status}")
    if health_status not in (200, 303):
        errors.append(f"health endpoint returned HTTP {health_status}")
    return {
        "checked_at_utc": utc_now(),
        "url": base_url,
        "status": "UP" if is_healthy else "DOWN",
        "healthy": is_healthy,
        "health_endpoint": {"status_code": health_status, "body": health_body.strip()[:80]},
        "cloud_app_status": {
            "status_code": cloud_status_code,
            "platform_status": cloud_status_payload.get("platformStatus") if cloud_status_payload else None,
            "app_status": cloud_status_payload.get("status") if cloud_status_payload else None,
        },
        "websocket": websocket,
        "application_root": {"status_code": root_status},
        "wake_attempts": attempts,
        "errors": errors,
        "paper_only": True,
        "live_execution_allowed": False,
    }


def load_state(path: Path) -> str | None:
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("status"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def save_state(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def append_log(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")


def send_webhook(url: str, result: dict[str, Any], transition: str) -> None:
    payload = {
        "event": "streamlit_health",
        "transition": transition,
        "status": result["status"],
        "checked_at_utc": result["checked_at_utc"],
        "url": result["url"],
        "errors": result["errors"],
        "paper_only": True,
        "live_execution_allowed": False,
        "text": f"Gold X Quant Lab Streamlit {result['status']}: {result['url']} ({transition})",
        "content": f"Gold X Quant Lab Streamlit {result['status']}: {result['url']} ({transition})",
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        if response.status >= 300:
            raise RuntimeError(f"webhook returned HTTP {response.status}")


def check_once(args: argparse.Namespace) -> int:
    result = probe(
        args.url,
        args.timeout,
        wake_attempts=getattr(args, "wake_attempts", 0),
        wake_interval=getattr(args, "wake_interval", 10.0),
    )
    state_path = Path(args.state_file)
    log_path = Path(args.log_file)
    previous = load_state(state_path)
    transition = None
    if previous and previous != result["status"]:
        transition = f"{previous}_TO_{result['status']}"
    elif previous is None:
        transition = f"UNKNOWN_TO_{result['status']}"

    result["transition"] = transition
    save_state(state_path, result)
    append_log(log_path, result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))

    if transition and args.webhook_url and (args.notify_initial or not transition.startswith("UNKNOWN_TO_UP")):
        try:
            send_webhook(args.webhook_url, result, transition)
        except (OSError, urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            print(f"webhook delivery failed: {exc}", file=sys.stderr)
            return 3
    return 0 if result["healthy"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("STREAMLIT_HEALTHCHECK_URL"), help="Base URL of the Streamlit deployment")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--state-file", default="artifacts/streamlit_health/state.json")
    parser.add_argument("--log-file", default="artifacts/streamlit_health/events.jsonl")
    parser.add_argument("--webhook-url", default=os.getenv("STREAMLIT_ALERT_WEBHOOK_URL"))
    parser.add_argument("--notify-initial", action="store_true", help="Alert on the first check, including initial UP")
    parser.add_argument("--interval-seconds", type=float, default=0, help="Poll continuously when greater than zero")
    parser.add_argument(
        "--wake-attempts",
        type=int,
        default=int(os.getenv("STREAMLIT_WAKE_ATTEMPTS", "0")),
        help="Re-check after touching the root URL this many times (wakes sleeping Cloud apps)",
    )
    parser.add_argument(
        "--wake-interval",
        type=float,
        default=float(os.getenv("STREAMLIT_WAKE_INTERVAL_SECONDS", "15")),
        help="Seconds between wake re-checks",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.url:
        print("STREAMLIT_HEALTHCHECK_URL or --url is required", file=sys.stderr)
        return 4
    if args.interval_seconds <= 0:
        return check_once(args)
    while True:
        check_once(args)
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
