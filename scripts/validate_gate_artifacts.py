"""Validate structured gate artifacts produced by a quant-lab run."""
from __future__ import annotations

import json
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gate_results import calculate_cio_decision, load_gate_result

REQUIRED = ("DATA_GATE", "AUDIT_GATE", "TRADING_GATE", "RISK_GATE", "STRESS_GATE", "CIO_GATE")


def validate_manifest(path: Path) -> list[str]:
    errors: list[str] = []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    gates: dict[str, dict] = {}
    for gate in REQUIRED:
        gate_path = Path(manifest.get("gates", {}).get(gate, ""))
        if not gate_path.is_absolute():
            gate_path = Path.cwd() / gate_path
        if not gate_path.exists():
            errors.append(f"{path}: missing {gate} file at {gate_path}")
            continue
        try:
            gates[gate] = load_gate_result(gate_path, expected_gate=gate)
        except Exception as exc:
            errors.append(f"{path}: invalid {gate}: {exc}")
    if len(gates) == len(REQUIRED):
        expected = calculate_cio_decision(gates).to_dict()
        actual = gates["CIO_GATE"]
        if actual.get("status") != expected.get("status"):
            errors.append(
                f"{path}: CIO status {actual.get('status')} does not match deterministic {expected.get('status')}"
            )
    return errors


def main() -> int:
    manifests = sorted(Path("artifacts").glob("*/run_manifest.json"))
    if not manifests:
        print("No run manifests found under artifacts/", file=sys.stderr)
        return 1
    errors = [error for manifest in manifests for error in validate_manifest(manifest)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Validated {len(manifests)} run manifest(s) and all gate files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
