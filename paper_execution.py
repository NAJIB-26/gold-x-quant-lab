"""Deterministic close-only paper execution for scenario decisions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from decision_policy import Decision


@dataclass(frozen=True)
class PaperTrade:
    scenario_id: str
    status: str
    action: str
    direction: int
    decision_date: str
    entry_date: str | None
    exit_date: str | None
    entry_price: float | None
    exit_price: float | None
    gross_return_pct: float | None
    fees_pct: float
    slippage_pct: float
    net_return_pct: float | None
    exit_reason: str | None
    decision_source: str
    policy_version: str
    execution_version: str = "paper_close_only_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _close_series(data: pd.DataFrame) -> pd.Series:
    date_col = "date" if "date" in data.columns else "datetime"
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date", keep="last")
    if frame.empty or (frame["close"] <= 0).any():
        raise ValueError("price data must contain positive close prices")
    return frame.set_index("date")["close"]


def execute_decision(
    decision: Decision,
    record: dict[str, Any],
    price_data: pd.DataFrame,
    *,
    fee_rate: float = 0.0005,
    slippage_rate: float = 0.0005,
) -> PaperTrade:
    """Execute one decision with next-close entry and close-only exits.

    The anchor close is never used as an executable fill. The first eligible
    fill is the next observed close, preventing same-bar lookahead. If neither
    target nor stop is reached, the position exits at the horizon endpoint.
    """
    if fee_rate < 0 or slippage_rate < 0:
        raise ValueError("fee_rate and slippage_rate must be non-negative")
    prices = _close_series(price_data)
    anchor_date = pd.Timestamp(record["anchor_date"])
    future = prices.loc[prices.index > anchor_date].iloc[: int(record["horizon_bars"])]
    if decision.direction == 0:
        return PaperTrade(
            scenario_id=decision.scenario_id, status="NO_ACTION", action=decision.action,
            direction=0, decision_date=decision.decision_date, entry_date=None, exit_date=None,
            entry_price=None, exit_price=None, gross_return_pct=None, fees_pct=0.0,
            slippage_pct=0.0, net_return_pct=0.0, exit_reason="policy_hold",
            decision_source=decision.decision_source, policy_version=decision.policy_version,
        )
    if len(future) < 1:
        return PaperTrade(
            scenario_id=decision.scenario_id, status="INSUFFICIENT_DATA", action=decision.action,
            direction=decision.direction, decision_date=decision.decision_date, entry_date=None,
            exit_date=None, entry_price=None, exit_price=None, gross_return_pct=None,
            fees_pct=fee_rate * 200.0, slippage_pct=slippage_rate * 200.0,
            net_return_pct=None, exit_reason=None, decision_source=decision.decision_source,
            policy_version=decision.policy_version,
        )

    entry_date = future.index[0]
    raw_entry = float(future.iloc[0])
    entry = raw_entry * (1.0 + slippage_rate * decision.direction)
    exit_date = future.index[-1]
    raw_exit = float(future.iloc[-1])
    reason = "horizon_end"
    for date, raw_price in future.iloc[1:].items():
        price = float(raw_price)
        if decision.direction == 1:
            if price >= float(decision.take_profit):
                exit_date, raw_exit, reason = date, price, "take_profit"
                break
            if price <= float(decision.stop_loss):
                exit_date, raw_exit, reason = date, price, "stop_loss"
                break
        else:
            if price <= float(decision.take_profit):
                exit_date, raw_exit, reason = date, price, "take_profit"
                break
            if price >= float(decision.stop_loss):
                exit_date, raw_exit, reason = date, price, "stop_loss"
                break
    exit_price = raw_exit * (1.0 - slippage_rate * decision.direction)
    gross_return = decision.direction * (exit_price / entry - 1.0)
    fees = fee_rate * 2.0
    net_return = gross_return - fees
    return PaperTrade(
        scenario_id=decision.scenario_id, status="EXECUTED", action=decision.action,
        direction=decision.direction, decision_date=decision.decision_date,
        entry_date=entry_date.date().isoformat(), exit_date=exit_date.date().isoformat(),
        entry_price=entry, exit_price=exit_price, gross_return_pct=gross_return * 100.0,
        fees_pct=fees * 100.0, slippage_pct=slippage_rate * 2.0 * 100.0,
        net_return_pct=net_return * 100.0, exit_reason=reason,
        decision_source=decision.decision_source, policy_version=decision.policy_version,
    )
