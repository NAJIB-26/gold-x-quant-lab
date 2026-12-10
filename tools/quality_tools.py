"""Deterministic quality gates used by institutional agents."""
from __future__ import annotations

import ast
import re
from crewai.tools import tool


@tool("audit_python_code")
def audit_python_code(code: str) -> str:
    """Reject obvious temporal leakage and unsafe validation patterns."""
    violations: list[str] = []
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"REJECTED: syntax error: {exc}"
    if re.search(r"shuffle\s*=\s*True", code):
        violations.append("shuffle=True is forbidden for time series")
    if re.search(r"train_test_split\s*\(", code) and "shuffle=False" not in code:
        violations.append("train_test_split requires an explicit shuffle=False or a time-aware splitter")
    if re.search(r"fit_transform\s*\([^)]*X", code) and "Pipeline" not in code:
        violations.append("preprocessing appears to be fit outside a Pipeline")
    if "Purged" not in code and "purge" not in code.lower():
        violations.append("no visible purge control")
    if "embargo" not in code.lower():
        violations.append("no visible embargo control")
    return "APPROVED: no deterministic violations found" if not violations else "REJECTED: " + "; ".join(violations)


@tool("check_risk_gate")
def check_risk_gate(max_drawdown_pct: float, limit_pct: float = 15.0) -> str:
    """Return a hard risk gate decision."""
    if max_drawdown_pct < 0:
        raise ValueError("max_drawdown_pct must be non-negative")
    return (
        f"PASS: max drawdown {max_drawdown_pct:.2f}% <= limit {limit_pct:.2f}%"
        if max_drawdown_pct <= limit_pct
        else f"FAIL: max drawdown {max_drawdown_pct:.2f}% > limit {limit_pct:.2f}%"
    )


@tool("check_trading_costs")
def check_trading_costs(commission_bps: float, slippage_bps: float) -> str:
    """Ensure a backtest declares non-negative transaction costs."""
    if commission_bps < 0 or slippage_bps < 0:
        return "FAIL: costs cannot be negative"
    if commission_bps == 0 and slippage_bps == 0:
        return "FAIL: zero commission and zero slippage are not an executable assumption"
    return f"PASS: commission={commission_bps:.2f} bps, slippage={slippage_bps:.2f} bps"
