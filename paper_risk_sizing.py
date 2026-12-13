"""Deterministic stop-distance position sizing for paper research."""
from __future__ import annotations

import math
from dataclasses import dataclass

from paper_risk_models import PaperRiskConfig


@dataclass(frozen=True)
class SizingResult:
    quantity: float
    risk_per_unit: float
    planned_risk_amount: float
    exposure: float
    stop_distance: float


def size_position(*, equity: float, entry_price: float, stop_loss: float, direction: int, config: PaperRiskConfig) -> SizingResult:
    if equity <= 0:
        raise ValueError("equity must be positive")
    if entry_price <= 0 or stop_loss <= 0:
        raise ValueError("entry_price and stop_loss must be positive")
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if (direction == 1 and stop_loss >= entry_price) or (direction == -1 and stop_loss <= entry_price):
        raise ValueError("stop_loss must be below entry for long and above entry for short")
    stop_distance = abs(entry_price - stop_loss)
    cost_per_unit = entry_price * config.contract_value * 2.0 * (config.fee_rate + config.slippage_rate)
    risk_per_unit = stop_distance * config.contract_value + cost_per_unit
    budget = equity * config.risk_per_trade_pct
    quantity = math.floor((budget / risk_per_unit) / config.quantity_step) * config.quantity_step
    quantity = round(max(quantity, 0.0), 12)
    return SizingResult(
        quantity=quantity,
        risk_per_unit=risk_per_unit,
        planned_risk_amount=quantity * risk_per_unit,
        exposure=quantity * entry_price * config.contract_value,
        stop_distance=stop_distance,
    )
