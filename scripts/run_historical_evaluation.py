"""Run the deterministic historical evaluation: python scripts/run_historical_evaluation.py IN OUT"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system_evaluation import write_evaluation


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: run_historical_evaluation.py INPUT_DIR OUTPUT_DIR")
    report = write_evaluation(sys.argv[1], sys.argv[2])
    print(json.dumps({"overall": report["overall"], "output": str(Path(sys.argv[2]) / "evaluation_report.json")}))


if __name__ == "__main__":
    main()
