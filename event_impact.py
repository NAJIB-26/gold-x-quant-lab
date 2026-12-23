"""Deterministic aggregation of the Event Analyst's structured events (no LLM).

The agent's coefficients are subjective, UNVALIDATED judgements. This module clamps and
combines them with fixed rules and exposes only a bounded volatility multiplier to the
forecast layer; the impact coefficient is annotation and never shifts a forecast median.
"""

from __future__ import annotations

import math
from typing import Any

HORIZON_DAYS = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "6m": 126, "12m": 252}
CONFIDENCE_WEIGHT = {"low": 0.5, "medium": 0.75, "high": 1.0}
VOL_MULTIPLIER_BOUNDS = (0.8, 2.0)
EVENT_SOURCE_STATUS = "UNVALIDATED"
# Share of an event's impact that is still news: markets move on the surprise, not the event.
PRICED_IN_WEIGHT = {"NOT_PRICED": 1.0, "PARTIALLY_PRICED": 0.5, "FULLY_PRICED": 0.1}
# Volatility builds before a scheduled event and collapses after it ("volatility crush").
# The 0.3 post-event weight is an assumption taken from equity-option behaviour, UNVALIDATED for gold.
PHASE_VOL_WEIGHT = {"PRE_EVENT": 1.0, "EVENT_DAY": 1.0, "POST_EVENT": 0.3}


def aggregate_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Per forecast horizon: net impact in [-1, 1] and a bounded volatility multiplier.

    An event affects every forecast horizon up to its own horizon.
    """
    result: dict[str, Any] = {}
    low, high = VOL_MULTIPLIER_BOUNDS
    for label, days in HORIZON_DAYS.items():
        active = [e for e in events if HORIZON_DAYS[e["horizon"]] >= days]
        weighted_impact = sum(
            e["impact_coefficient"] * CONFIDENCE_WEIGHT[e["confidence"]] * PRICED_IN_WEIGHT[e["priced_in"]]
            for e in active
        )
        weighted_vol = sum(
            e["volatility_adjustment_pct"] * CONFIDENCE_WEIGHT[e["confidence"]] * PHASE_VOL_WEIGHT[e["phase"]]
            for e in active
        ) / 100
        result[label] = {
            "events": len(active),
            "net_impact": round(math.tanh(weighted_impact), 4),
            "vol_multiplier": round(min(max(1 + weighted_vol, low), high), 4),
        }
    return {
        "evidence_status": EVENT_SOURCE_STATUS,
        "note": "Subjective, unvalidated; only vol_multiplier may widen a forecast fan; net_impact never moves the median. net_impact counts only the not-yet-priced share of each event.",
        "by_horizon": result,
    }


def apply_event_overlay(document: dict[str, Any], aggregate: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a forecast document whose fans are scaled around the median by the
    bounded volatility multiplier. Overlay horizons are flagged and never logged to the registry."""
    out = {**document, "event_overlay": True, "horizons": []}
    for item in document["horizons"]:
        info = aggregate["by_horizon"].get(item["label"], {"vol_multiplier": 1.0, "net_impact": 0.0, "events": 0})
        mult = info["vol_multiplier"]
        q = item["quantile_prices"]
        mid = q["p50"]
        scaled = {name: round(mid + (value - mid) * mult, 2) for name, value in q.items()}
        out["horizons"].append({
            **item, "quantile_prices": scaled, "live_anchor": True,  # keeps it out of the registry
            "event_overlay": {"vol_multiplier": mult, "net_impact": info["net_impact"],
                              "events": info["events"], "evidence_status": EVENT_SOURCE_STATUS},
        })
    return out
