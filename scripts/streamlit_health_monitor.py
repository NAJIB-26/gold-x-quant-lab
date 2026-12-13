"""Monitor a Streamlit deployment and emit edge-triggered webhook alerts.

The monitor is deliberately independent from CrewAI, trading, and CIO gates.
It checks the Streamlit health endpoint and the application root, writes a
small JSONL audit log, and can run once (CI) or continuously (local/service).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HEALTH_PATH = "/_stcore/health"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalise_url(value: str) -> str:
    return value.rstrip("/")


def get_json(url: str, timeout: float) -> tuple[int, str, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": "gold-x-quant-lab-health-monitor/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(4096).decode("utf-8", errors="replace")
            return response.status, body, None
    except urllib.error.HTTPError as exc:
        body = exc.read(4096).decode("utf-8", errors="replace")
        return exc.code, body, f"HTTP {exc.code}"
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return 0, "", f"{type(exc).__name__}: {exc}"


def probe(base_url: str, timeout: float) -> dict[str, Any]:
    base_url = normalise_url(base_url)
    health_status, health_body, health_error = get_json(base_url + HEALTH_PATH, timeout)
    root_status, _, root_error = get_json(base_url + "/", timeout)
    healthy = health_status == 200 and health_body.strip().lower() == "ok" and root_status < 500
    errors = [item for item in (health_error, root_error) if item]
    if health_status != 200:
        errors.append(f"health endpoint returned HTTP {health_status}")
    if root_status >= 500:
        errors.append(f"application root returned HTTP {root_status}")
    return {
        "checked_at_utc": utc_now(),
        "url": base_url,
        "status": "UP" if healthy else "DOWN",
        "healthy": healthy,
        "health_endpoint": {"status_code": health_status, "body": health_body.strip()[:80]},
        "application_root": {"status_code": root_status},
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
        headers={"Content-Type": "application/json", "User-Agent": "gold-x-quant-lab-health-monitor/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        if response.status >= 300:
            raise RuntimeError(f"webhook returned HTTP {response.status}")


def check_once(args: argparse.Namespace) -> int:
    result = probe(args.url, args.timeout)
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
