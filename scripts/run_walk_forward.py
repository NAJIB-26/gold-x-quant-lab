"""Run deterministic paper decisions for registered historical scenarios."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_policy import RangeDecisionPolicy
from paper_execution import execute_decision


def _records(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("status") == "OPEN":
            rows.append(item)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prices", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--min-expected-return", type=float, default=0.0)
    parser.add_argument("--fee-rate", type=float, default=0.0005)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    args = parser.parse_args()
    records = _records(Path(args.registry))
    prices = pd.read_csv(args.prices)
    policy = RangeDecisionPolicy(args.min_expected_return)
    trades = []
    for record in sorted(records, key=lambda item: (item.get("anchor_date", ""), item["scenario_id"])):
        decision = policy.decide(record)
        trade = execute_decision(decision, record, prices, fee_rate=args.fee_rate, slippage_rate=args.slippage_rate)
        trades.append({"decision": decision.to_dict(), "trade": trade.to_dict()})
    output = {"policy_version": "range_policy_v1", "execution_version": "paper_close_only_v1", "trade_count": len(trades), "trades": trades}
    destination = Path(args.output_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"trade_count": len(trades), "output": str(destination)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
