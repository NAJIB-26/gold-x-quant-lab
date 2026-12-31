"""Risk-overlay study: can volatility targeting or a 200-day trend filter bring the reference
momentum strategy inside the 15% drawdown limit without a data-mined rescue?

Research only (paper-only, UNVALIDATED). Overlays are fixed ex ante (no fitting): all signals use
information up to the previous close (one-session shift). Reduces risk by construction, so passing
the drawdown gate is NOT evidence of predictive edge; edge is reported separately and never claimed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest import CRISIS_WINDOWS, RISK_DRAWDOWN_LIMIT_PCT, ROUND_TRIP_COST_BPS, _load_prices

NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"
PRIMARY = {"target_vol": 0.10, "vol_window": 20, "leverage_cap": 1.0, "trend_window": 200}
VOL_TARGETS = (0.08, 0.10, 0.12)
VOL_WINDOWS = (20, 60)


def _base_position(close: pd.Series, lookback: int = 20) -> pd.Series:
    mom = close.pct_change(lookback)
    return np.sign(mom).fillna(0.0)


def build_positions(close: pd.Series, *, target_vol: float | None, vol_window: int,
                    trend_window: int | None, leverage_cap: float = 1.0) -> pd.Series:
    """Position decided at close t, applied to the return of t+1 (shifted by the caller)."""
    position = _base_position(close)
    if trend_window:
        trend = np.sign(close - close.rolling(trend_window).mean())
        # trade the momentum signal only when it agrees with the long-run trend; warm-up = flat
        position = position.where(position == trend, 0.0)
        position[close.rolling(trend_window).mean().isna()] = 0.0
    if target_vol:
        realized = close.pct_change().rolling(vol_window).std(ddof=1) * math.sqrt(252)
        scale = (target_vol / realized).clip(upper=leverage_cap)
        position = position * scale.fillna(0.0)
    return position


def simulate(close: pd.Series, position: pd.Series, cost_bps: float = ROUND_TRIP_COST_BPS) -> pd.Series:
    held = position.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    return held * close.pct_change() - turnover * (cost_bps / 10000.0)


def _max_dd_pct(returns: pd.Series) -> float:
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    return float(-(equity / equity.cummax() - 1.0).min() * 100.0)


def _metrics(returns: pd.Series) -> dict[str, Any]:
    r = returns.dropna()
    if len(r) < 30:
        return {"observations": int(len(r)), "status": "INSUFFICIENT"}
    vol = float(r.std(ddof=1) * math.sqrt(252))
    return {"observations": int(len(r)), "net_return_pct": round(float(((1 + r).prod() - 1) * 100), 2),
            "max_drawdown_pct": round(_max_dd_pct(r), 2), "annualized_vol_pct": round(vol * 100, 2),
            "sharpe": round(float(r.mean() * 252 / vol), 3) if vol > 0 else None}


def block_bootstrap_p(returns: pd.Series, *, block: int = 20, reps: int = 2000, seed: int = 11) -> float:
    """One-sided p-value that the mean daily return is > 0 (centered stationary-style block bootstrap)."""
    r = returns.dropna().to_numpy()
    n = len(r)
    if n < 100:
        return 1.0
    centered = r - r.mean()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, math.ceil(n / block)))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    sample_means = centered[idx.reshape(reps, -1)[:, :n]].mean(axis=1)
    return float((sample_means >= r.mean()).mean())


def evaluate_variant(prices: pd.DataFrame, name: str, **kwargs: Any) -> dict[str, Any]:
    close = prices.set_index("date")["close"]
    returns = simulate(close, build_positions(close, **kwargs))
    out: dict[str, Any] = {"name": name, "params": kwargs, "crises": {}}
    for crisis, (start, end) in CRISIS_WINDOWS.items():
        out["crises"][crisis] = _metrics(returns[start:end])
    mid = returns.index[len(returns) // 2]
    out["full"] = _metrics(returns)
    out["p_mean_return_gt_zero"] = round(block_bootstrap_p(returns), 4)
    out["first_half"], out["second_half"] = _metrics(returns[:mid]), _metrics(returns[mid:])
    dds = [c.get("max_drawdown_pct") for c in out["crises"].values()]
    out["within_drawdown_limit"] = all(d is not None and d <= RISK_DRAWDOWN_LIMIT_PCT for d in dds)
    return out


def run_study(input_dir: str | Path) -> dict[str, Any]:
    path = Path(input_dir) / "XAU_USD.csv"
    base = {"notice": NOTICE, "paper_only": True, "live_execution_allowed": False,
            "evidence_status": "UNVALIDATED", "limit_pct": RISK_DRAWDOWN_LIMIT_PCT}
    if not path.exists():
        return {**base, "status": "BLOCKED_DATA_MISSING", "blocking_reason": "XAU_USD.csv missing"}
    prices = _load_prices(path)
    p = PRIMARY
    variants = [
        evaluate_variant(prices, "baseline", target_vol=None, vol_window=20, trend_window=None),
        evaluate_variant(prices, "vol_target", target_vol=p["target_vol"], vol_window=p["vol_window"], trend_window=None),
        evaluate_variant(prices, "trend_200", target_vol=None, vol_window=20, trend_window=p["trend_window"]),
        evaluate_variant(prices, "vol_target+trend_200", target_vol=p["target_vol"], vol_window=p["vol_window"], trend_window=p["trend_window"]),
    ]
    sensitivity = [evaluate_variant(prices, f"vol_target tv={tv} w={w}", target_vol=tv, vol_window=w, trend_window=None)
                   for tv in VOL_TARGETS for w in VOL_WINDOWS]
    by_name = {v["name"]: v for v in variants}
    passing = [v["name"] for v in variants[1:] if v["within_drawdown_limit"]]
    robust = sum(1 for v in sensitivity if v["within_drawdown_limit"])
    base_sharpe = by_name["baseline"]["full"].get("sharpe")
    verdicts = []
    for name in passing:
        v = by_name[name]
        halves_ok = all((v[h].get("sharpe") or -9) >= (by_name["baseline"][h].get("sharpe") or -9) - 0.05
                        for h in ("first_half", "second_half"))
        alpha = 0.05 / len(variants[1:])  # Bonferroni across the three overlay candidates
        verdicts.append({"variant": name, "risk_gate_would_pass": True, "sharpe_not_worse_in_both_halves": halves_ok,
                         "p_mean_return_gt_zero": v["p_mean_return_gt_zero"], "bonferroni_alpha": round(alpha, 4),
                         "edge_survives_correction": v["p_mean_return_gt_zero"] < alpha,
                         "full_sharpe": v["full"].get("sharpe"), "baseline_sharpe": base_sharpe})
    return {**base, "status": "COMPUTED", "primary_parameters_fixed_ex_ante": p, "variants": variants,
            "vol_target_sensitivity": sensitivity, "sensitivity_cells_within_limit": f"{robust}/{len(sensitivity)}",
            "passing_variants": verdicts,
            "interpretation": ("An overlay that meets the drawdown limit lowers risk by construction. It is NOT evidence "
                               "of predictive edge; adoption into the RISK gate reference strategy needs a separate review."),
            "trials_counted": len(variants) + len(sensitivity)}


def write_study(input_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    report = run_study(input_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "risk_overlay_study.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
