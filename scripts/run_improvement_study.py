"""python scripts/run_improvement_study.py INPUT_DIR OUTPUT_DIR"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extended_features import write_extended_study
from improvement_study import write_study
from risk_overlay_study import write_study as write_overlay_study
from risk_overlay_study import write_study as write_overlay_study


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: run_improvement_study.py INPUT_DIR OUTPUT_DIR")
    report = write_study(sys.argv[1], sys.argv[2])
    extended = write_extended_study(sys.argv[1], sys.argv[2])
    overlay = write_overlay_study(sys.argv[1], sys.argv[2])
    print(json.dumps({"fans": {"verdict": report["verdict"], "accepted": report["accepted"]},
                      "extra_features": {"status": extended["status"], "verdict": extended.get("verdict")},
                      "risk_overlay": {"status": overlay["status"], "passing": overlay.get("passing_variants", [])}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
