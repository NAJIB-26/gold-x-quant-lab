"""Orchestration layer for deterministic, paper-only signal execution."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

from decision_policy import decision_from_research_signal
from paper_execution import execute_decision
from paper_execution_ledger import PaperExecutionLedger
from paper_execution_models import PaperExecutionRun, PaperSettlement


HORIZON_BARS = {"daily": 1, "weekly": 5, "monthly": 21, "3m": 63, "6m": 126, "12m": 252}
# Agents and the forecast engine label horizons 1d/1w/1m/3m/6m/12m; map them to engine names.
HORIZON_ALIASES = {
    "1d": "daily", "1w": "weekly", "5d": "weekly", "1m": "monthly", "month": "monthly",
    "quarterly": "3m", "semiannual": "6m", "annual": "12m", "1y": "12m", "yearly": "12m",
}


def normalize_horizon(value: Any) -> str:
    text = str(value or "").strip().lower()
    return HORIZON_ALIASES.get(text, text)


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def settlement_from_trade(trade: dict[str, Any]) -> PaperSettlement:
    return PaperSettlement(
        position_id=trade["scenario_id"],
        signal_id=trade["scenario_id"],
        status=trade["status"],
        exit_date=trade.get("exit_date"),
        exit_price=trade.get("exit_price"),
        exit_reason=trade.get("exit_reason"),
        gross_return_pct=trade.get("gross_return_pct"),
        fees_pct=trade.get("fees_pct", 0.0),
        slippage_pct=trade.get("slippage_pct", 0.0),
        net_return_pct=trade.get("net_return_pct"),
    )


class PaperExecutionEngine:
    """Run validated research signals through the existing close-only core."""

    def __init__(self, ledger: PaperExecutionLedger):
        self.ledger = ledger

    def execute_run(
        self,
        signals: list[dict[str, Any]],
        prices: pd.DataFrame,
        *,
        run_id: str,
        input_snapshot_id: str,
        config: dict[str, Any] | None = None,
        fee_rate: float = 0.0005,
        slippage_rate: float = 0.0005,
    ) -> dict[str, Any]:
        config = config or {}
        run = PaperExecutionRun(
            run_id=run_id,
            input_snapshot_id=input_snapshot_id,
            config_hash=stable_hash(config),
            policy_version="agent_signal_v1",
            execution_version="paper_close_only_v1",
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )
        run.to_dict()
        results: list[dict[str, Any]] = []
        for signal in signals:
            signal_id = str(signal.get("signal_id", "missing"))
            if self.ledger._existing(run_id, signal_id, "SIGNAL_ACCEPTED"):
                results.append({"signal_id": signal_id, "status": "DUPLICATE"})
                self.ledger.append(run_id=run_id, entity_id=signal_id, event_type="DUPLICATE", payload={"reason": "signal already accepted"})
                continue
            try:
                horizon = normalize_horizon(signal.get("horizon"))
                if horizon not in HORIZON_BARS:
                    raise ValueError("unsupported horizon")
                if signal.get("paper_only") is not True or signal.get("live_execution_allowed") is not False:
                    raise ValueError("signal is not explicitly paper-only")
                decision, record = decision_from_research_signal(signal, HORIZON_BARS[horizon])
                self.ledger.append(run_id=run_id, entity_id=signal_id, event_type="SIGNAL_ACCEPTED", payload={"signal_id": signal_id, "action": signal.get("action")})
                self.ledger.append(run_id=run_id, entity_id=signal_id, event_type="DECISION_CREATED", payload=decision.to_dict())
                trade = execute_decision(decision, record, prices, fee_rate=fee_rate, slippage_rate=slippage_rate).to_dict()
                settlement = settlement_from_trade(trade)
                if settlement.status == "EXECUTED":
                    self.ledger.append(run_id=run_id, entity_id=signal_id, event_type="POSITION_OPENED", payload={"entry_date": trade["entry_date"], "entry_price": trade["entry_price"]})
                    self.ledger.append(run_id=run_id, entity_id=signal_id, event_type="POSITION_EXITED", payload={"exit_date": trade["exit_date"], "exit_reason": trade["exit_reason"]})
                    event_type = "SETTLED"
                elif settlement.status == "INSUFFICIENT_DATA":
                    event_type = "INSUFFICIENT_DATA"
                else:
                    event_type = "SETTLED"
                self.ledger.append(run_id=run_id, entity_id=signal_id, event_type=event_type, payload=settlement.to_dict())
                results.append({"signal": signal, "decision": decision.to_dict(), "settlement": settlement.to_dict()})
            except (KeyError, TypeError, ValueError) as exc:
                self.ledger.append(run_id=run_id, entity_id=signal_id, event_type="BLOCKED", payload={"reason": str(exc)})
                results.append({"signal_id": signal_id, "status": "BLOCKED", "reason": str(exc)})
        return {
            "run": run.to_dict(),
            "status": "COMPLETED",
            "trade_count": len(results),
            "results": results,
            "ledger_errors": self.ledger.verify_chain(),
            "paper_only": True,
            "live_execution_allowed": False,
        }
