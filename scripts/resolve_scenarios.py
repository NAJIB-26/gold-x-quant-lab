"""Resolve registered scenarios against later prices and append outcomes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenario_outcomes import append_outcomes, resolve_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prices", required=True)
    parser.add_argument("--registry", default="artifacts/scenarios/registry.jsonl")
    parser.add_argument("--outcomes", default="artifacts/scenarios/outcomes.jsonl")
    parser.add_argument("--alpha", type=float, default=0.20)
    parser.add_argument("--path-definition", choices=["close_only"], default="close_only")
    args = parser.parse_args()

    registry_path = Path(args.registry)
    records = []
    if registry_path.exists():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and item.get("status") == "OPEN":
                records.append(item)
    prices = pd.read_csv(args.prices)
    outcomes = resolve_records(records, prices, alpha=args.alpha, path_definition=args.path_definition)
    added = append_outcomes(args.outcomes, outcomes)
    print(json.dumps({"scenarios": len(records), "resolved_or_pending": len(outcomes), "added": added, "outcomes": args.outcomes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
