"""Accuracy ledger: every resolved forecast beside the realized price, plus per-horizon statistics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from forecast_registry import ISSUED, RESOLVED, _read

LEDGER_COLUMNS = (
    "source", "label", "anchor_date", "target_date", "realized_date", "anchor_price",
    "forecast_p10", "forecast_p50", "forecast_p90", "realized_price", "error", "abs_pct_error",
    "in_p10_p90", "in_p25_p75", "pinball",
)


def ledger_rows(registry_dir: str | Path) -> list[dict[str, Any]]:
    directory = Path(registry_dir)
    issued = {(r["anchor_date"], r["label"]): r for r in _read(directory / ISSUED)}
    rows = []
    for res in _read(directory / RESOLVED):
        rec = issued.get((res["anchor_date"], res["label"]))
        if rec is None:
            continue
        q = rec["quantile_prices"]
        realized = res["realized_price"]
        rows.append({
            "source": res.get("source", rec.get("source", "LIVE")),
            "label": res["label"], "anchor_date": res["anchor_date"],
            "target_date": res["target_date"], "realized_date": res["realized_date"],
            "anchor_price": rec["anchor_price"],
            "forecast_p10": q["p10"], "forecast_p50": q["p50"], "forecast_p90": q["p90"],
            "realized_price": realized,
            "error": round(realized - q["p50"], 2),
            "abs_pct_error": round(abs(realized - q["p50"]) / q["p50"] * 100, 4),
            "in_p10_p90": res["in_p10_p90"], "in_p25_p75": res["in_p25_p75"], "pinball": res["pinball"],
        })
    return sorted(rows, key=lambda r: (r["anchor_date"], r["label"]))


def pending_rows(registry_dir: str | Path) -> list[dict[str, Any]]:
    directory = Path(registry_dir)
    done = {(r["anchor_date"], r["label"]) for r in _read(directory / RESOLVED)}
    return [
        {"source": r.get("source", "LIVE"), "label": r["label"], "anchor_date": r["anchor_date"],
         "target_date": r["target_date"], "anchor_price": r["anchor_price"],
         "forecast_p10": r["quantile_prices"]["p10"], "forecast_p50": r["quantile_prices"]["p50"],
         "forecast_p90": r["quantile_prices"]["p90"]}
        for r in _read(directory / ISSUED) if (r["anchor_date"], r["label"]) not in done
    ]


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (source, horizon) accuracy statistics."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["label"]), []).append(row)
    out = []
    for (source, label), items in sorted(groups.items()):
        n = len(items)
        out.append({
            "source": source, "label": label, "resolved": n,
            "coverage80": round(float(np.mean([r["in_p10_p90"] for r in items])), 3),
            "coverage50": round(float(np.mean([r["in_p25_p75"] for r in items])), 3),
            "mape_pct": round(float(np.mean([r["abs_pct_error"] for r in items])), 3),
            "bias": round(float(np.mean([r["error"] for r in items])), 2),
            "mean_pinball": round(float(np.mean([r["pinball"] for r in items])), 3),
        })
    return out


def write_ledger_files(registry_dir: str | Path) -> dict[str, Path]:
    directory = Path(registry_dir)
    rows = ledger_rows(directory)
    csv_path = directory / "accuracy_ledger.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = directory / "accuracy_summary.json"
    summary_path.write_text(json.dumps(summarize(rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ledger": csv_path, "summary": summary_path}
