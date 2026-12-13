"""Typed contracts for the paper risk and capital engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PaperRiskConfig:
    initial_capital: float
    base_currency: str = "USD"
    risk_per_trade_pct: float = 0.01
    max_gross_exposure_pct: float = 1.0
    max_net_exposure_pct: float = 1.0
    max_concurrent_positions: int = 5
    max_symbol_concentration_pct: float = 1.0
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.10
    contract_value: float = 1.0
    quantity_step: float = 1.0
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0005
    paper_only: bool = True
    live_execution_allowed: bool = False

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.initial_capital <= 0:
            errors.append("initial_capital must be positive")
        for name in ("risk_per_trade_pct", "max_gross_exposure_pct", "max_net_exposure_pct", "max_symbol_concentration_pct", "max_daily_loss_pct", "max_drawdown_pct"):
            if getattr(self, name) < 0:
                errors.append(f"{name} must be non-negative")
        if self.max_concurrent_positions < 0:
            errors.append("max_concurrent_positions must be non-negative")
        if self.contract_value <= 0 or self.quantity_step <= 0:
            errors.append("contract_value and quantity_step must be positive")
        if self.fee_rate < 0 or self.slippage_rate < 0:
            errors.append("fee_rate and slippage_rate must be non-negative")
        if self.paper_only is not True:
            errors.append("paper_only must be true")
        if self.live_execution_allowed is not False:
            errors.append("live_execution_allowed must be false")
        return errors

    def to_dict(self) -> dict[str, Any]:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid risk config: " + "; ".join(errors))
        return asdict(self)


@dataclass(frozen=True)
class PaperCapitalSnapshot:
    snapshot_id: str
    run_id: str
    as_of_utc: str
    equity: float
    cash: float
    reserved_margin: float
    realized_pnl: float
    unrealized_pnl: float | None
    gross_exposure: float
    net_exposure: float
    drawdown_pct: float
    daily_pnl_pct: float
    open_positions: int
    risk_state: str = "ACTIVE"
    source_event_hash: str = "initial"
    peak_equity: float | None = None
    paper_only: bool = True
    live_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PaperRiskDecision:
    decision_id: str
    run_id: str
    signal_id: str
    status: str
    direction: int
    quantity: float
    planned_risk_amount: float
    planned_risk_pct: float
    exposure_after: float
    limits_checked: dict[str, dict[str, Any]]
    risk_config_hash: str
    capital_snapshot_id: str
    blocking_reasons: list[str] = field(default_factory=list)
    paper_only: bool = True
    live_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
