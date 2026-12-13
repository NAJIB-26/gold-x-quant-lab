"""Reproducible monitoring metrics for paper execution results."""
from __future__ import annotations

from typing import Any


def summarize_run(run_output: dict[str, Any]) -> dict[str, Any]:
    results = run_output.get("results", [])
    settlements = [item.get("settlement") for item in results if item.get("settlement")]
    completed = [item for item in settlements if item.get("status") == "EXECUTED" and item.get("net_return_pct") is not None]
    returns = [float(item["net_return_pct"]) for item in completed]
    by_status: dict[str, int] = {}
    for item in results:
        status = str(item.get("status") or (item.get("settlement") or {}).get("status") or "UNKNOWN")
        by_status[status] = by_status.get(status, 0) + 1
    accepted_count = sum(1 for item in results if item.get("signal") is not None or item.get("decision") is not None)
    blocked_count = by_status.get("BLOCKED", 0)
    duplicate_count = by_status.get("DUPLICATE", 0)
    insufficient_data_count = by_status.get("INSUFFICIENT_DATA", 0)
    cumulative = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for value in returns:
        cumulative += value
        peak = max(peak, cumulative)
        max_drawdown = max(max_drawdown, peak - cumulative)
    return {
        "trade_count": len(results),
        "accepted_count": accepted_count,
        "blocked_count": blocked_count,
        "duplicate_count": duplicate_count,
        "insufficient_data_count": insufficient_data_count,
        "settled_count": len(completed),
        "status_counts": by_status,
        "mean_net_return_pct": sum(returns) / len(returns) if returns else None,
        "total_net_return_pct": sum(returns) if returns else None,
        "max_drawdown_pct": max_drawdown if returns else None,
        "ledger_errors": list(run_output.get("ledger_errors", [])),
        "quality_status": "BLOCKED" if run_output.get("ledger_errors") else "LOW_SAMPLE" if len(completed) < 30 else "RELIABLE",
        "paper_only": run_output.get("paper_only") is True,
        "live_execution_allowed": run_output.get("live_execution_allowed") is True,
    }
