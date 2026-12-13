"""CLI for deterministic scenario evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenario_evaluator import evaluate_scenario_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, help="CSV containing date/datetime and close")
    parser.add_argument("--scenarios", required=True, help="JSON list or {scenarios: [...]} file")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument("--min-observations", type=int, default=30)
    args = parser.parse_args()
    report = evaluate_scenario_file(
        args.prices, args.scenarios, args.output_json, args.output_csv,
        min_observations=args.min_observations,
    )
    print(json.dumps({
        "evaluator": report["evaluator"],
        "scenario_count": report["scenario_count"],
        "output_json": args.output_json,
        "output_csv": args.output_csv,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
