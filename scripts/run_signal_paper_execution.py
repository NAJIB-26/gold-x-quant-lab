"""Execute validated experimental agent signals in paper simulation only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_policy import decision_from_research_signal
from paper_execution import execute_decision

from paper_execution_engine import HORIZON_BARS, normalize_horizon


def _signals(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "agents" in payload:
        return [item["experimental_signal"] for item in payload["agents"] if item.get("experimental_signal")]
    if isinstance(payload, list):
        return payload
    raise ValueError("signal JSON must be a list or an agent_trace object")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", required=True, help="agent_trace.json or a list of signal objects")
    parser.add_argument("--prices", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--fee-rate", type=float, default=0.0005)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    args = parser.parse_args()
    prices = pd.read_csv(args.prices)
    results = []
    for signal in _signals(Path(args.signals)):
        horizon = normalize_horizon(signal.get("horizon"))
        if horizon not in HORIZON_BARS:
            results.append({"signal_id": signal.get("signal_id"), "status": "BLOCKED", "reason": "unsupported horizon"})
            continue
        try:
            decision, record = decision_from_research_signal(signal, HORIZON_BARS[horizon])
            trade = execute_decision(decision, record, prices, fee_rate=args.fee_rate, slippage_rate=args.slippage_rate)
            results.append({"signal": signal, "decision": decision.to_dict(), "trade": trade.to_dict()})
        except (KeyError, TypeError, ValueError) as exc:
            results.append({"signal_id": signal.get("signal_id"), "status": "BLOCKED", "reason": str(exc)})
    output = {
        "execution_version": "paper_close_only_v1",
        "decision_source": "agent_research_signal",
        "live_execution_allowed": False,
        "trade_count": len(results),
        "results": results,
    }
    destination = Path(args.output_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"count": len(results), "output": str(destination), "live_execution_allowed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
