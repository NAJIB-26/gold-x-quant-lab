"""Deterministic crisis-period backtests for the XAU/USD research workflow.

The report uses a transparent 20-session price-momentum reference strategy until
an executable model signal is supplied. Signals are shifted by one session so
same-day look-ahead is impossible. All reported values come from the supplied
XAU/USD CSV; missing input produces a BLOCKED report instead of synthetic data.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


LOOKBACK_SESSIONS = 20
ROUND_TRIP_COST_BPS = 7.0
CRISIS_WINDOWS = {
    "2008": ("2008-01-01", "2008-12-31"),
    "2020": ("2020-01-01", "2020-12-31"),
}


REFERENCE_STRATEGY_CODE = """\
# xau_usd_20d_momentum_reference (executed by backtest.py, not by an LLM)
momentum = close.pct_change(20)
position = momentum.map(lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)).shift(1)  # no same-day look-ahead
turnover = position.diff().abs()
net_return = position * close.pct_change() - turnover * (7.0 / 10000.0)  # 7 bps per position change
# No model is fitted and there is no train/test split, so purge=0 and embargo=0 are not applicable.
# No shuffle, no preprocessing fit, no tuning on a holdout.
"""


@dataclass
class CrisisBacktestReport:
    crisis: str
    status: str
    strategy_name: str
    start_date: str
    end_date: str
    observations: int = 0
    active_strategy_observations: int = 0
    trades: int = 0
    gross_return_pct: float | None = None
    net_return_pct: float | None = None
    buy_and_hold_return_pct: float | None = None
    max_drawdown_pct: float | None = None
    annualized_volatility_pct: float | None = None
    win_rate_pct: float | None = None
    transaction_cost_bps: float = ROUND_TRIP_COST_BPS
    lookback_sessions: int = LOOKBACK_SESSIONS
    blocking_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _empty_report(crisis: str, reason: str) -> CrisisBacktestReport:
    start, end = CRISIS_WINDOWS[crisis]
    return CrisisBacktestReport(
        crisis=crisis,
        status="BLOCKED",
        strategy_name="xau_usd_20d_momentum_reference",
        start_date=start,
        end_date=end,
        blocking_reason=reason,
    )


def _max_drawdown(equity: pd.Series) -> float:
    drawdown = equity / equity.cummax() - 1.0
    return float(-drawdown.min() * 100.0)


def _load_prices(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    date_column = "datetime" if "datetime" in frame.columns else "date"
    if date_column not in frame.columns or "close" not in frame.columns:
        raise ValueError("XAU/USD CSV must contain datetime/date and close columns")
    frame["date"] = pd.to_datetime(frame[date_column], errors="coerce", utc=True).dt.tz_localize(None)
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date")
    frame = frame.drop_duplicates(subset=["date"], keep="last")
    if frame.empty:
        raise ValueError("XAU/USD CSV has no valid price rows")
    return frame[["date", "close"]].reset_index(drop=True)


def _calculate_report(
    prices: pd.DataFrame,
    crisis: str,
    *,
    lookback: int = LOOKBACK_SESSIONS,
    cost_bps: float = ROUND_TRIP_COST_BPS,
    window: tuple[str, str] | None = None,
) -> CrisisBacktestReport:
    start, end = window or CRISIS_WINDOWS[crisis]
    report = CrisisBacktestReport(
        crisis=crisis,
        status="BLOCKED",
        strategy_name="xau_usd_20d_momentum_reference",
        start_date=start,
        end_date=end,
        transaction_cost_bps=cost_bps,
        lookback_sessions=lookback,
    )
    prices = prices.copy()
    prices["daily_return"] = prices["close"].pct_change()
    prices["momentum"] = prices["close"].pct_change(lookback)
    # The signal is shifted one session: today's position only uses yesterday's
    # completed momentum observation.
    prices["position"] = prices["momentum"].map(lambda value: 1.0 if value > 0 else (-1.0 if value < 0 else 0.0)).shift(1)
    prices["position"] = prices["position"].fillna(0.0)
    prices["turnover"] = prices["position"].diff().abs().fillna(prices["position"].abs())
    prices["gross_strategy_return"] = prices["position"] * prices["daily_return"]
    prices["net_strategy_return"] = prices["gross_strategy_return"] - prices["turnover"] * (cost_bps / 10000.0)

    window = prices[(prices["date"] >= pd.Timestamp(start)) & (prices["date"] <= pd.Timestamp(end))].copy()
    report.observations = int(len(window))
    active = window[window["position"] != 0].copy()
    report.active_strategy_observations = int(len(active))
    if len(window) < 30 or len(active) < 10:
        report.blocking_reason = "Insufficient valid crisis observations or warm-up history for an auditable strategy result."
        return report

    gross_equity = (1.0 + window["gross_strategy_return"].fillna(0.0)).cumprod()
    net_equity = (1.0 + window["net_strategy_return"].fillna(0.0)).cumprod()
    buy_hold_equity = (1.0 + window["daily_return"].fillna(0.0)).cumprod()
    net_returns = window["net_strategy_return"].dropna()
    report.status = "COMPUTED"
    report.trades = int((window["turnover"] > 0).sum())
    report.gross_return_pct = float((gross_equity.iloc[-1] - 1.0) * 100.0)
    report.net_return_pct = float((net_equity.iloc[-1] - 1.0) * 100.0)
    report.buy_and_hold_return_pct = float((buy_hold_equity.iloc[-1] - 1.0) * 100.0)
    report.max_drawdown_pct = _max_drawdown(net_equity)
    report.annualized_volatility_pct = float(net_returns.std(ddof=1) * math.sqrt(252) * 100.0)
    report.win_rate_pct = float((net_returns[window.loc[net_returns.index, "position"] != 0] > 0).mean() * 100.0)
    return report


SENSITIVITY_LOOKBACKS = (10, 20, 60)
SENSITIVITY_COSTS_BPS = (3.5, 7.0, 14.0, 21.0)
SENSITIVITY_OFFSET_MONTHS = (-3, 3)
RISK_DRAWDOWN_LIMIT_PCT = 15.0


def _cell(report: CrisisBacktestReport) -> dict:
    return {
        "status": report.status,
        "window": [report.start_date, report.end_date],
        "lookback_sessions": report.lookback_sessions,
        "transaction_cost_bps": report.transaction_cost_bps,
        "net_return_pct": report.net_return_pct,
        "max_drawdown_pct": report.max_drawdown_pct,
        "trades": report.trades,
        "blocking_reason": report.blocking_reason,
    }


def sensitivity_analysis(prices: pd.DataFrame) -> dict:
    """Deterministic sensitivity of the reference strategy: lookback, cost and window offset.

    Offsets shift each crisis window by whole months (a "block offset") to show whether the
    result depends on the exact calendar boundaries. Nothing here is fitted or tuned.
    """
    out: dict = {"strategy_name": "xau_usd_20d_momentum_reference", "grids": {}}
    for crisis, (start, end) in CRISIS_WINDOWS.items():
        lookbacks = [_cell(_calculate_report(prices, crisis, lookback=lb)) for lb in SENSITIVITY_LOOKBACKS]
        costs = [_cell(_calculate_report(prices, crisis, cost_bps=c)) for c in SENSITIVITY_COSTS_BPS]
        offsets = []
        for months in SENSITIVITY_OFFSET_MONTHS:
            shifted = (
                (pd.Timestamp(start) + pd.DateOffset(months=months)).strftime("%Y-%m-%d"),
                (pd.Timestamp(end) + pd.DateOffset(months=months)).strftime("%Y-%m-%d"),
            )
            cell = _cell(_calculate_report(prices, crisis, window=shifted))
            cell["offset_months"] = months
            offsets.append(cell)
        computed = [c for c in lookbacks + costs + offsets if c["status"] == "COMPUTED"]
        worst_dd = max((c["max_drawdown_pct"] for c in computed), default=None)
        out["grids"][crisis] = {
            "lookback": lookbacks, "transaction_cost": costs, "window_offset": offsets,
            "cells_computed": len(computed),
            "cells_total": len(lookbacks) + len(costs) + len(offsets),
            "cells_net_positive": sum(1 for c in computed if (c["net_return_pct"] or 0) > 0),
            "worst_max_drawdown_pct": worst_dd,
            "cells_within_drawdown_limit": sum(
                1 for c in computed if c["max_drawdown_pct"] is not None and c["max_drawdown_pct"] <= RISK_DRAWDOWN_LIMIT_PCT
            ),
        }
    return out


def run_crisis_backtest_reports(csv_path: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Write one JSON report per crisis plus a combined human-readable report."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        prices = _load_prices(csv_path)
        reports = {crisis: _calculate_report(prices, crisis) for crisis in CRISIS_WINDOWS}
        sensitivity = sensitivity_analysis(prices)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        reports = {crisis: _empty_report(crisis, str(exc)) for crisis in CRISIS_WINDOWS}
        sensitivity = {"status": "BLOCKED", "blocking_reason": str(exc), "grids": {}}
    sens_path = output / "crisis_sensitivity.json"
    sens_path.write_text(json.dumps(sensitivity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    paths: dict[str, Path] = {"sensitivity": sens_path}
    for crisis, report in reports.items():
        path = output / f"crisis_{crisis}.json"
        path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        paths[crisis] = path

    lines = [
        "# XAU/USD Crisis Backtest Report",
        "",
        "Strategy: `xau_usd_20d_momentum_reference`",
        "Signals use the prior session's completed 20-session momentum; no same-day look-ahead.",
        f"Transaction cost assumption: {ROUND_TRIP_COST_BPS:.1f} bps per position change.",
        "",
    ]
    for crisis, report in reports.items():
        lines.extend([f"## Crisis {crisis}", "", f"Status: **{report.status}**", ""])
        if report.status == "COMPUTED":
            lines.extend([
                f"- Period: {report.start_date} to {report.end_date}",
                f"- Observations: {report.observations} ({report.active_strategy_observations} active strategy sessions)",
                f"- Trades/position changes: {report.trades}",
                f"- Gross strategy return: {report.gross_return_pct:.2f}%",
                f"- Net strategy return: {report.net_return_pct:.2f}%",
                f"- Buy-and-hold return: {report.buy_and_hold_return_pct:.2f}%",
                f"- Maximum drawdown: {report.max_drawdown_pct:.2f}%",
                f"- Annualized volatility: {report.annualized_volatility_pct:.2f}%",
                f"- Win rate: {report.win_rate_pct:.2f}%",
            ])
        else:
            lines.append(f"- Blocking reason: {report.blocking_reason}")
        lines.append("")
    combined = output / "crisis_performance_report.md"
    combined.write_text("\n".join(lines), encoding="utf-8")
    paths["combined"] = combined
    return paths
