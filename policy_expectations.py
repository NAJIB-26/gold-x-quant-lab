"""What the 2-year Treasury yield implies about the policy path, from archived series only.

gap = DGS2 - midpoint of the Fed funds target range. A positive gap means the market prices
tightening over the next ~2 years (net of term premium, which this proxy cannot separate); a
negative gap means easing. It is a rough proxy, not a probability: Atlanta Fed / CME FedWatch give
meeting-level odds. Research data only; paper-only, UNVALIDATED.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"


def _series(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    column = "datetime" if "datetime" in frame.columns else "date"
    value = "close" if "close" in frame.columns else "value"
    frame["d"] = pd.to_datetime(frame[column], errors="coerce")
    frame["v"] = pd.to_numeric(frame[value], errors="coerce")
    frame = frame.dropna(subset=["d", "v"]).drop_duplicates("d", keep="last").sort_values("d")
    return frame.set_index("d")["v"]


def policy_gap_series(input_dir: str | Path) -> pd.Series:
    """Daily gap in percentage points; only dates where all three series have an observation."""
    root = Path(input_dir)
    missing = [f for f in ("DGS2.csv", "DFEDTARU.csv", "DFEDTARL.csv") if not (root / f).exists()]
    if missing:
        raise FileNotFoundError("missing archived series: " + ", ".join(missing))
    frame = pd.concat({"y2": _series(root / "DGS2.csv"), "u": _series(root / "DFEDTARU.csv"),
                       "l": _series(root / "DFEDTARL.csv")}, axis=1)
    frame[["u", "l"]] = frame[["u", "l"]].ffill()  # the target changes on meeting days only
    frame = frame.dropna()
    return (frame["y2"] - (frame["u"] + frame["l"]) / 2).rename("policy_gap_2y")


def policy_expectation_summary(input_dir: str | Path) -> dict[str, Any]:
    base = {"notice": NOTICE, "paper_only": True, "live_execution_allowed": False,
            "evidence_status": "UNVALIDATED", "definition": "DGS2 minus midpoint of Fed funds target range (pp)"}
    try:
        gap = policy_gap_series(input_dir)
    except (OSError, KeyError, ValueError) as exc:
        return {**base, "status": "BLOCKED", "blocking_reason": f"{type(exc).__name__}: {exc}"}
    if len(gap) < 25:
        return {**base, "status": "BLOCKED", "blocking_reason": "fewer than 25 overlapping observations"}
    latest = float(gap.iloc[-1])
    rank = float((gap <= latest).mean())
    if latest > 0.25:
        reading = "PRICES_TIGHTENING"
    elif latest < -0.25:
        reading = "PRICES_EASING"
    else:
        reading = "PRICES_HOLD"
    return {**base, "status": "COMPUTED", "latest_date": gap.index[-1].date().isoformat(),
            "gap_pp": round(latest, 3), "change_5_sessions_pp": round(latest - float(gap.iloc[-6]), 3),
            "change_20_sessions_pp": round(latest - float(gap.iloc[-21]), 3),
            "percentile_in_history": round(rank, 3), "reading": reading,
            "caveat": "2y yield includes term premium; this is a proxy, not meeting odds"}
