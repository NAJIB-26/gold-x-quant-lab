"""Typed records for the phase-3 paper execution engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PaperExecutionRun:
    run_id: str
    input_snapshot_id: str
    config_hash: str
    policy_version: str
    execution_version: str
    fee_rate: float
    slippage_rate: float
    paper_only: bool = True
    live_execution_allowed: bool = False

    def validate(self) -> list[str]:
        errors = []
        if not self.run_id or not self.input_snapshot_id or not self.config_hash:
            errors.append("run_id, input_snapshot_id, and config_hash are required")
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
            raise ValueError("Invalid execution run: " + "; ".join(errors))
        return asdict(self)


@dataclass(frozen=True)
class PaperExecutionEvent:
    event_id: str
    run_id: str
    entity_id: str
    event_type: str
    event_time_utc: str
    payload: dict[str, Any]
    event_hash: str
    previous_event_hash: str | None = None
    source_timestamp: str | None = None
    paper_only: bool = True
    live_execution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PaperOrder:
    order_id: str
    signal_id: str
    side: str
    eligible_fill_after: str
    fill_status: str
    fill_price: float | None = None
    fill_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PaperPosition:
    position_id: str
    signal_id: str
    direction: int
    entry_date: str
    entry_price: float
    take_profit: float | None
    stop_loss: float | None
    horizon_end: str | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PaperSettlement:
    position_id: str
    signal_id: str
    status: str
    exit_date: str | None
    exit_price: float | None
    exit_reason: str | None
    gross_return_pct: float | None
    fees_pct: float
    slippage_pct: float
    net_return_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
