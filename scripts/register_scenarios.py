"""Register evaluated scenarios into the append-only scenario registry."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenario_registry import ScenarioRegistry, make_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-json", required=True)
    parser.add_argument("--scenarios-json", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--registry", default="artifacts/scenarios/registry.jsonl")
    parser.add_argument("--price-sha256")
    args = parser.parse_args()

    evaluation = json.loads(Path(args.evaluation_json).read_text(encoding="utf-8"))
    raw = json.loads(Path(args.scenarios_json).read_text(encoding="utf-8"))
    scenarios = raw.get("scenarios", raw) if isinstance(raw, dict) else raw
    if not isinstance(scenarios, list):
        raise ValueError("scenario JSON must be a list or an object with a scenarios list")
    evaluations = evaluation.get("evaluations", [])
    if len(scenarios) != len(evaluations):
        raise ValueError("scenario and evaluation counts must match")

    records = []
    for scenario, result in zip(scenarios, evaluations):
        if result.get("status") == "BLOCKED" or not result.get("anchor_date"):
            continue
        state = {
            "momentum": (result.get("anchor_momentum_20d_pct") or 0.0) / 100.0,
            "volatility_ann": (result.get("anchor_volatility_20d_ann_pct") or 0.0) / 100.0,
            "trend_regime": result.get("anchor_trend_regime"),
            "volatility_regime": result.get("anchor_volatility_regime"),
        }
        records.append(make_record(
            scenario,
            run_id=args.run_id,
            anchor_date=result["anchor_date"],
            anchor_price=result["anchor_price"],
            horizon_bars=evaluation["horizon_bars"][result["horizon"]],
            market_state=state,
            price_sha256=args.price_sha256,
        ))
    added = ScenarioRegistry(args.registry).append_many(records)
    print(json.dumps({"registered": len(records), "added": added, "registry": args.registry}, ensure_ascii=False))


if __name__ == "__main__":
    main()
