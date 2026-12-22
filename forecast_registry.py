"""Append-only, hash-chained registry of issued forecasts and their out-of-sample resolutions.

Forecasts are logged once per (origin date, horizon); a later run resolves each one against
the realized close on or after its target date. Resolutions feed ``promotion_status``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecast_engine import _pinball, QUANTILES

ISSUED = "issued.jsonl"
RESOLVED = "resolved.jsonl"


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _digest(record: dict[str, Any], prev_hash: str) -> str:
    body = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256((prev_hash + body).encode("utf-8")).hexdigest()


def _append(path: Path, record: dict[str, Any]) -> None:
    existing = _read(path)
    prev = existing[-1]["hash"] if existing else ""
    record = {**record, "prev_hash": prev}
    record["hash"] = _digest({k: v for k, v in record.items() if k not in {"hash"}}, prev)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def verify_chain(path: Path) -> bool:
    prev = ""
    for record in _read(path):
        body = {k: v for k, v in record.items() if k != "hash"}
        if record.get("prev_hash") != prev or _digest(body, prev) != record.get("hash"):
            return False
        prev = record["hash"]
    return True


def log_forecasts(document: dict[str, Any], registry_dir: str | Path, *, source: str = "LIVE") -> int:
    """Log each horizon once; the live-anchored daily fan is not logged (it is an intraday view)."""
    directory = Path(registry_dir)
    directory.mkdir(parents=True, exist_ok=True)
    issued_path = directory / ISSUED
    seen = {(r["anchor_date"], r["label"]) for r in _read(issued_path)}
    added = 0
    for item in document["horizons"]:
        key = (item["anchor_date"], item["label"])
        if item.get("live_anchor") or key in seen:
            continue
        _append(issued_path, {
            "anchor_date": item["anchor_date"], "label": item["label"],
            "target_date": item["target_date"], "anchor_price": item["anchor_price"],
            "quantile_prices": item["quantile_prices"], "method": item["method"],
            "calibration_k": item["calibration_k"], "generated_at_utc": document["generated_at_utc"],
            "experimental": True, "live_execution_allowed": False, "source": source,
        })
        added += 1
    return added


def resolve_forecasts(prices: pd.Series, registry_dir: str | Path) -> list[dict[str, Any]]:
    """Resolve every issued forecast whose target date has a realized close; returns all resolutions."""
    directory = Path(registry_dir)
    resolved_path = directory / RESOLVED
    done = {(r["anchor_date"], r["label"]) for r in _read(resolved_path)}
    for record in _read(directory / ISSUED):
        key = (record["anchor_date"], record["label"])
        if key in done:
            continue
        target = pd.Timestamp(record["target_date"])
        later = prices[prices.index >= target]
        if later.empty:
            continue
        realized = float(later.iloc[0])
        q = record["quantile_prices"]
        prices_q = {quantile: q[f"p{int(quantile * 100)}"] for quantile in QUANTILES}
        _append(resolved_path, {
            "anchor_date": record["anchor_date"], "label": record["label"],
            "target_date": record["target_date"], "realized_date": later.index[0].date().isoformat(),
            "realized_price": round(realized, 2),
            "in_p10_p90": q["p10"] <= realized <= q["p90"],
            "in_p25_p75": q["p25"] <= realized <= q["p75"],
            "source": record.get("source", "LIVE"),
            "pinball": round(_pinball(prices_q, realized), 4),
        })
    return _read(resolved_path)


def resolved_by_label(registry_dir: str | Path, *, source: str = "LIVE") -> dict[str, list[dict[str, Any]]]:
    """Resolved forecasts per horizon; only LIVE ones count towards promotion by default."""
    out: dict[str, list[dict[str, Any]]] = {}
    for record in _read(Path(registry_dir) / RESOLVED):
        if record.get("source", "LIVE") != source:
            continue
        out.setdefault(record["label"], []).append(record)
    return out


def backfill_registry(prices: pd.Series, registry_dir: str | Path, *, step: int = 5, count: int = 80) -> int:
    """Seed the accuracy database with retrospective forecasts made only from past data.

    Backfilled records are flagged ``source=BACKFILL`` (raw, uncalibrated fans) and are
    excluded from promotion metrics, which count LIVE forecasts only.
    """
    from forecast_engine import HORIZONS, _log_returns, _raw_log_fan, MIN_HISTORY

    directory = Path(registry_dir)
    directory.mkdir(parents=True, exist_ok=True)
    issued_path = directory / ISSUED
    seen = {(r["anchor_date"], r["label"]) for r in _read(issued_path)}
    values = prices.to_numpy(dtype=float)
    returns = _log_returns(prices)
    last = len(values) - 1
    added = 0
    for label, horizon in HORIZONS.items():
        origins = [o for o in range(last - horizon, MIN_HISTORY, -step)][:count][::-1]
        for origin in origins:
            anchor_date = prices.index[origin].date().isoformat()
            if (anchor_date, label) in seen:
                continue
            fan = _raw_log_fan(returns[:origin], horizon)
            anchor = values[origin]
            target = (prices.index[origin] + pd.offsets.BDay(horizon)).date().isoformat()
            _append(issued_path, {
                "anchor_date": anchor_date, "label": label, "target_date": target,
                "anchor_price": round(float(anchor), 2),
                "quantile_prices": {f"p{int(q * 100)}": round(float(anchor * np.exp(v)), 2) for q, v in fan.items()},
                "method": "backfill_raw_uncalibrated", "calibration_k": 1.0,
                "generated_at_utc": "BACKFILL", "experimental": True,
                "live_execution_allowed": False, "source": "BACKFILL",
            })
            added += 1
    return added
