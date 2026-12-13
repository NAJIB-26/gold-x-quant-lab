"""Deterministic paper risk and hypothetical capital engine."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from paper_execution_engine import stable_hash
from paper_execution_ledger import PaperExecutionLedger
from paper_risk_models import PaperCapitalSnapshot, PaperRiskConfig, PaperRiskDecision
from paper_risk_sizing import size_position


class PaperRiskCapitalEngine:
    def __init__(self, config: PaperRiskConfig, ledger: PaperExecutionLedger | None = None):
        errors = config.validate()
        if errors:
            raise ValueError("Invalid risk config: " + "; ".join(errors))
        self.config = config
        self.ledger = ledger

    def initial_snapshot(self, *, run_id: str, snapshot_id: str = "capital_initial", as_of_utc: str | None = None) -> PaperCapitalSnapshot:
        snapshot = PaperCapitalSnapshot(
            snapshot_id=snapshot_id,
            run_id=run_id,
            as_of_utc=as_of_utc or datetime.now(timezone.utc).isoformat(),
            equity=self.config.initial_capital,
            cash=self.config.initial_capital,
            reserved_margin=0.0,
            realized_pnl=0.0,
            unrealized_pnl=0.0,
            gross_exposure=0.0,
            net_exposure=0.0,
            drawdown_pct=0.0,
            daily_pnl_pct=0.0,
            open_positions=0,
            peak_equity=self.config.initial_capital,
        )
        self._event(run_id, snapshot_id, "CAPITAL_INITIALIZED", snapshot.to_dict())
        return snapshot

    def evaluate(
        self,
        signal: dict[str, Any],
        snapshot: PaperCapitalSnapshot,
        open_positions: list[dict[str, Any]],
        *,
        run_id: str,
        decision_id: str | None = None,
    ) -> PaperRiskDecision:
        signal_id = str(signal.get("signal_id", "missing"))
        decision_id = decision_id or f"risk_{stable_hash({'run_id': run_id, 'signal_id': signal_id, 'snapshot': snapshot.snapshot_id})[:24]}"
        config_hash = stable_hash(self.config.to_dict())
        limits: dict[str, dict[str, Any]] = {}
        blockers: list[str] = []
        direction = 1 if signal.get("action") == "BUY" else -1 if signal.get("action") == "SELL" else 0
        if snapshot.risk_state != "ACTIVE":
            blockers.append(f"account risk_state is {snapshot.risk_state}")
        if signal.get("paper_only") is not True or signal.get("live_execution_allowed") is not False:
            blockers.append("signal is not explicitly paper-only")
        if direction == 0:
            return self._decision(decision_id, run_id, signal_id, "CLOSED", 0, 0.0, 0.0, 0.0, snapshot.gross_exposure, limits, config_hash, snapshot.snapshot_id, blockers)
        try:
            entry = float(signal.get("entry_price") or signal["anchor_price"])
            stop = float(signal["stop_loss"])
            sizing = size_position(equity=snapshot.equity, entry_price=entry, stop_loss=stop, direction=direction, config=self.config)
        except (KeyError, TypeError, ValueError) as exc:
            blockers.append(str(exc))
            return self._decision(decision_id, run_id, signal_id, "BLOCKED_DATA", direction, 0.0, 0.0, 0.0, snapshot.gross_exposure, limits, config_hash, snapshot.snapshot_id, blockers)

        gross_before = sum(float(item.get("notional", 0.0)) for item in open_positions)
        net_before = sum(float(item.get("notional", 0.0)) * int(item.get("direction", 0)) for item in open_positions)
        symbol = str(signal.get("symbol", "XAU/USD"))
        symbol_before = sum(float(item.get("notional", 0.0)) for item in open_positions if item.get("symbol", "XAU/USD") == symbol)
        gross_after = gross_before + sizing.exposure
        net_after = abs(net_before + direction * sizing.exposure)
        concentration_after = symbol_before + sizing.exposure
        checks = {
            "risk_per_trade": {"value": sizing.planned_risk_amount / snapshot.equity, "limit": self.config.risk_per_trade_pct},
            "gross_exposure": {"value": gross_after / snapshot.equity, "limit": self.config.max_gross_exposure_pct},
            "net_exposure": {"value": net_after / snapshot.equity, "limit": self.config.max_net_exposure_pct},
            "symbol_concentration": {"value": concentration_after / snapshot.equity, "limit": self.config.max_symbol_concentration_pct},
            "concurrent_positions": {"value": len(open_positions) + 1, "limit": self.config.max_concurrent_positions},
            "daily_loss": {"value": max(0.0, -snapshot.daily_pnl_pct), "limit": self.config.max_daily_loss_pct},
            "drawdown": {"value": snapshot.drawdown_pct, "limit": self.config.max_drawdown_pct},
        }
        for name, check in checks.items():
            limits[name] = {**check, "passed": check["value"] <= check["limit"]}
            if not limits[name]["passed"]:
                blockers.append(f"{name} exceeds limit")
        if sizing.quantity <= 0:
            blockers.append("sized quantity is zero")
        if snapshot.cash < sizing.exposure:
            blockers.append("insufficient available cash for modeled reserve")
        status = "APPROVED_FOR_PAPER" if not blockers else "REJECTED_LIMIT" if all("exceeds limit" in item or "quantity" in item or "cash" in item for item in blockers) else "BLOCKED_DATA"
        decision = self._decision(decision_id, run_id, signal_id, status, direction, sizing.quantity, sizing.planned_risk_amount, sizing.planned_risk_amount / snapshot.equity, gross_after, limits, config_hash, snapshot.snapshot_id, blockers)
        self._event(run_id, decision_id, "RISK_DECISION_CREATED", decision.to_dict())
        return decision

    def apply_settlement(self, snapshot: PaperCapitalSnapshot, settlement: dict[str, Any], *, run_id: str, as_of_utc: str | None = None) -> PaperCapitalSnapshot:
        notional = float(settlement.get("notional", 0.0))
        net_return_pct = settlement.get("net_return_pct")
        pnl = notional * float(net_return_pct) / 100.0 if net_return_pct is not None else 0.0
        equity = snapshot.equity + pnl
        peak = max(float(snapshot.peak_equity or snapshot.equity), equity)
        drawdown = max(0.0, (peak - equity) / peak) if peak else 0.0
        daily_pnl_pct = snapshot.daily_pnl_pct + (pnl / snapshot.equity if snapshot.equity else 0.0)
        halted = drawdown > self.config.max_drawdown_pct or daily_pnl_pct < -self.config.max_daily_loss_pct
        state = "HALTED" if halted else snapshot.risk_state
        updated = PaperCapitalSnapshot(
            snapshot_id=f"{snapshot.snapshot_id}_next",
            run_id=run_id,
            as_of_utc=as_of_utc or datetime.now(timezone.utc).isoformat(),
            equity=equity,
            cash=snapshot.cash + pnl + snapshot.reserved_margin,
            reserved_margin=0.0,
            realized_pnl=snapshot.realized_pnl + pnl,
            unrealized_pnl=0.0,
            gross_exposure=0.0,
            net_exposure=0.0,
            drawdown_pct=drawdown,
            daily_pnl_pct=daily_pnl_pct,
            open_positions=max(0, snapshot.open_positions - 1),
            risk_state=state,
            source_event_hash=stable_hash(settlement),
            peak_equity=peak,
        )
        self._event(run_id, updated.snapshot_id, "CAPITAL_MARKED", updated.to_dict())
        if halted:
            self._event(run_id, updated.snapshot_id, "ACCOUNT_HALTED", {"drawdown_pct": drawdown, "daily_pnl_pct": daily_pnl_pct})
        return updated

    def _decision(self, decision_id, run_id, signal_id, status, direction, quantity, risk_amount, risk_pct, exposure, limits, config_hash, snapshot_id, blockers):
        return PaperRiskDecision(decision_id, run_id, signal_id, status, direction, quantity, risk_amount, risk_pct, exposure, limits, config_hash, snapshot_id, blockers)

    def _event(self, run_id: str, entity_id: str, event_type: str, payload: dict[str, Any]) -> None:
        if self.ledger:
            self.ledger.append(run_id=run_id, entity_id=entity_id, event_type=event_type, payload=payload)
