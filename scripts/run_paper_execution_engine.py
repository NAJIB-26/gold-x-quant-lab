"""Run the phase-3 paper execution engine from an agent trace or signal list."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_execution_engine import PaperExecutionEngine
from paper_execution_ledger import PaperExecutionLedger
from paper_execution_metrics import summarize_run


def load_signals(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "agents" in payload:
        return [item["experimental_signal"] for item in payload["agents"] if item.get("experimental_signal")]
    if isinstance(payload, list):
        return payload
    raise ValueError("signals JSON must be a list or an agent_trace object")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", required=True)
    parser.add_argument("--prices", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input-snapshot-id", required=True)
    parser.add_argument("--ledger", help="defaults to <output directory>/events.jsonl")
    parser.add_argument("--fee-rate", type=float, default=0.0005)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    args = parser.parse_args()
    output_path = Path(args.output_json)
    ledger_path = Path(args.ledger) if args.ledger else output_path.parent / "events.jsonl"
    engine = PaperExecutionEngine(PaperExecutionLedger(ledger_path))
    result = engine.execute_run(
        load_signals(Path(args.signals)),
        pd.read_csv(args.prices),
        run_id=args.run_id,
        input_snapshot_id=args.input_snapshot_id,
        config={"fee_rate": args.fee_rate, "slippage_rate": args.slippage_rate},
        fee_rate=args.fee_rate,
        slippage_rate=args.slippage_rate,
    )
    result["metrics"] = summarize_run(result)
    result["ledger_path"] = str(ledger_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": args.run_id, "output": str(output_path), "ledger": str(ledger_path), "live_execution_allowed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
