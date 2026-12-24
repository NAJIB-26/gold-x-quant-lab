"""Wire validated experimental signals into the paper risk and execution engines.

Shadow mode: the pipeline never needs CIO approval to run (paper trades risk no capital and are
how unapproved signals get evidence), but every output carries the CIO decision and
``approved_by_cio`` so a paper result can never be mistaken for an approved strategy.
All output is paper-only; live execution is impossible by construction.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from paper_execution_engine import PaperExecutionEngine
from paper_execution_ledger import PaperExecutionLedger
from paper_execution_metrics import summarize_run
from paper_risk_engine import PaperRiskCapitalEngine
from paper_risk_models import PaperRiskConfig

PAPER_NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"
DEFAULT_INITIAL_CAPITAL = 100_000.0
# Operational kill-switch of the paper account. It must stay strictly tighter than the 15% maximum
# drawdown the research RISK_GATE tolerates (backtest.RISK_DRAWDOWN_LIMIT_PCT): halt before breach.
PAPER_MAX_DRAWDOWN_PCT = 0.10


def extract_signals(trace: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        item["experimental_signal"]
        for item in (trace or {}).get("agents", [])
        if isinstance(item, dict) and item.get("experimental_signal")
    ]


def _write(out_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paper_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return result


def run_paper_pipeline(
    trace: dict[str, Any] | None,
    prices_csv: str | Path,
    out_dir: str | Path,
    *,
    run_id: str,
    cio_status: str | None,
    initial_capital: float | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    base = {
        "run_id": run_id, "notice": PAPER_NOTICE, "paper_only": True, "live_execution_allowed": False,
        "cio_decision": cio_status, "approved_by_cio": cio_status == "GO_FOR_FURTHER_RESEARCH", "mode": "SHADOW",
    }
    signals = extract_signals(trace)
    if not signals:
        return _write(out, {**base, "status": "NO_SIGNALS", "signals": 0, "results": []})
    try:
        prices = pd.read_csv(prices_csv)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return _write(out, {**base, "status": "BLOCKED", "reason": f"price file unusable: {exc}", "signals": len(signals)})

    capital = float(initial_capital or os.getenv("PAPER_INITIAL_CAPITAL") or DEFAULT_INITIAL_CAPITAL)
    ledger = PaperExecutionLedger(out / "events.jsonl")
    risk = PaperRiskCapitalEngine(PaperRiskConfig(initial_capital=capital, max_drawdown_pct=PAPER_MAX_DRAWDOWN_PCT), ledger)
    execution = PaperExecutionEngine(ledger)
    snapshot = risk.initial_snapshot(run_id=run_id, snapshot_id=f"capital_{run_id}")

    approved: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    exposure: dict[str, float] = {}
    for signal in signals:
        decision = risk.evaluate(signal, snapshot, [], run_id=run_id)
        risk_rows.append(decision.to_dict())
        if decision.status == "APPROVED_FOR_PAPER":
            approved.append(signal)
            exposure[str(signal.get("signal_id"))] = decision.exposure_after

    executed = {"results": []}
    if approved:
        executed = execution.execute_run(
            approved, prices, run_id=run_id, input_snapshot_id=f"input_{run_id}",
            config={"capital": capital}, fee_rate=risk.config.fee_rate, slippage_rate=risk.config.slippage_rate,
        )
        for item in executed["results"]:
            settlement = item.get("settlement")
            if settlement and settlement.get("status") == "EXECUTED":
                snapshot = risk.apply_settlement(
                    snapshot, {**settlement, "notional": exposure.get(str(item["signal"].get("signal_id")), 0.0)},
                    run_id=run_id,
                )
    result = {
        **base,
        "status": "COMPLETED",
        "signals": len(signals),
        "risk_decisions": risk_rows,
        "rejected_by_risk": sum(1 for r in risk_rows if r["status"] != "APPROVED_FOR_PAPER"),
        "results": executed["results"],
        "metrics": summarize_run(executed) if approved else {},
        "capital": {"initial": capital, "equity": snapshot.equity, "drawdown_pct": snapshot.drawdown_pct,
                    "risk_state": snapshot.risk_state, "paper_max_drawdown_pct": PAPER_MAX_DRAWDOWN_PCT},
        "ledger_errors": ledger.verify_chain(),
    }
    return _write(out, result)
