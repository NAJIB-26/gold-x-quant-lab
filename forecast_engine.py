"""Deterministic probabilistic gold-price forecast engine (research only, no LLM).

Produces quantile fans per horizon from verified daily closes. Every output carries the
mandatory experimental flags. Point forecasts have no demonstrated edge: the median is the
no-change price and the value of the engine is the *width and calibration* of the fan.

Methods (documented in each horizon's ``method`` field):
- 1 and 5 days: EWMA-volatility-scaled empirical standardized returns (the 5-day fan scales
  the one-day sigma by sqrt(5); the daily fan reacts to the live price).
- 21/63/126/252 days: empirical unconditional h-day log-return quantiles (median-centred)
  over a trailing window; research on this archive showed no gain from conditioning at
  these horizons.
- Every fan is widened/narrowed by a walk-forward calibration factor so that its nominal
  80% interval covers about 80% of past outcomes.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
HORIZONS: dict[str, int] = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "6m": 126, "12m": 252}
QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
EWMA_LAMBDA = 0.94
TRAILING_WINDOW = 2520  # about ten trading years
MIN_HISTORY = 1500
PROMOTION_MIN_RESOLVED = 30
PROMOTION_COVERAGE_RANGE = (0.75, 0.85)

BANNER = (
    "مخرجات تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ. "
    "EXPERIMENTAL RESEARCH ONLY — PAPER SIMULATION — NO LIVE EXECUTION."
)
STANDING_WARNINGS = (
    "Fan quantiles describe historical uncertainty, not a prediction of direction.",
    "The median is the no-change price; no point-forecast edge has been demonstrated.",
    "Results are unvalidated until enough forecasts are resolved out of sample.",
)


class ForecastDataError(ValueError):
    """Raised when prices are missing or unusable; the engine never invents data."""


def load_prices(csv_path: str | Path) -> pd.Series:
    """Load verified daily closes (``datetime`` or ``date`` column, ``close``)."""
    path = Path(csv_path)
    if not path.exists():
        raise ForecastDataError(f"price file not found: {path.name}")
    frame = pd.read_csv(path)
    date_col = next((c for c in ("datetime", "date") if c in frame.columns), None)
    if date_col is None or "close" not in frame.columns:
        raise ForecastDataError("price file needs a date/datetime column and a close column")
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    series = pd.Series(close.to_numpy(), index=dates).dropna()
    series = series[~series.index.isna()]
    series = series[series > 0].sort_index()
    series = series[~series.index.duplicated(keep="last")]
    if len(series) < MIN_HISTORY + 300:
        raise ForecastDataError(f"need at least {MIN_HISTORY + 300} daily closes, got {len(series)}")
    return series


def _log_returns(prices: pd.Series) -> np.ndarray:
    return np.diff(np.log(prices.to_numpy(dtype=float)))


def ewma_sigma(returns: np.ndarray, lam: float = EWMA_LAMBDA) -> np.ndarray:
    """EWMA daily volatility; ``sigma[t]`` uses returns up to and including ``t``."""
    var = np.empty_like(returns)
    var[0] = np.var(returns[: min(len(returns), 60)]) or 1e-8
    for t in range(1, len(returns)):
        var[t] = lam * var[t - 1] + (1 - lam) * returns[t] ** 2
    return np.sqrt(var)


def _raw_log_fan(returns: np.ndarray, horizon: int) -> dict[float, float]:
    """Median-centred log-return quantiles for one horizon from data up to now."""
    if horizon <= 5:
        sigma = ewma_sigma(returns)
        csum = np.concatenate([[0.0], np.cumsum(returns)])
        # h-day return standardized by the sqrt(h)-scaled sigma known at the window start
        window = csum[horizon + 1:] - csum[1:-horizon] if horizon > 1 else returns[1:]
        scale_hist = sigma[:-horizon] * np.sqrt(horizon) if horizon > 1 else sigma[:-1]
        z = (window / scale_hist)[-TRAILING_WINDOW:]
        z = z - np.median(z)
        scale = sigma[-1] * np.sqrt(horizon)
        return {q: float(np.quantile(z, q) * scale) for q in QUANTILES}
    csum = np.concatenate([[0.0], np.cumsum(returns)])
    window = csum[horizon:] - csum[:-horizon]
    window = window[-TRAILING_WINDOW:]
    window = window - np.median(window)
    return {q: float(np.quantile(window, q)) for q in QUANTILES}


def _apply_calibration(fan: dict[float, float], k: float) -> dict[float, float]:
    return {q: v * k for q, v in fan.items()}


def _pinball(price_quantiles: dict[float, float], realized: float) -> float:
    total = 0.0
    for q, value in price_quantiles.items():
        diff = realized - value
        total += max(q * diff, (q - 1) * diff)
    return total / len(price_quantiles)


def walk_forward(prices: pd.Series, horizon: int, *, step: int = 21, max_origins: int = 240) -> dict[str, Any]:
    """Out-of-sample check: fan at each origin from past data only, scored on the realized price."""
    values = prices.to_numpy(dtype=float)
    returns = _log_returns(prices)
    last_origin = len(values) - 1 - horizon
    origins = list(range(MIN_HISTORY, last_origin + 1, step))[-max_origins:]
    errors, halfwidths, cover80, cover50, pinball = [], [], [], [], []
    for origin in origins:
        fan = _raw_log_fan(returns[:origin], horizon)  # returns[:origin] ends at price index origin
        anchor = values[origin]
        realized = np.log(values[origin + horizon] / anchor)
        errors.append(abs(realized))
        halfwidths.append((fan[0.90] - fan[0.10]) / 2)
        cover80.append(fan[0.10] <= realized <= fan[0.90])
        cover50.append(fan[0.25] <= realized <= fan[0.75])
        prices_q = {q: anchor * np.exp(v) for q, v in fan.items()}
        pinball.append(_pinball(prices_q, anchor * np.exp(realized)))
    if not origins:
        return {"n": 0}
    ratio = np.array(errors) / np.maximum(np.array(halfwidths), 1e-12)
    k = float(np.quantile(ratio, 0.80))
    return {
        "n": len(origins),
        "raw_coverage80": float(np.mean(cover80)),
        "raw_coverage50": float(np.mean(cover50)),
        "mean_pinball": float(np.mean(pinball)),
        "calibration_k": float(min(max(k, 0.5), 2.0)),
    }


def forecast_horizon(prices: pd.Series, label: str, *, anchor_price: float | None = None,
                     live: bool = False, evaluate: bool = True) -> dict[str, Any]:
    horizon = HORIZONS[label]
    returns = _log_returns(prices)
    anchor_date = prices.index[-1]
    anchor = float(prices.iloc[-1])
    if anchor_price is not None:
        if anchor_price <= 0:
            raise ForecastDataError("anchor price must be positive")
        if horizon == 1:
            # Live layer: fold the live move into the volatility estimate.
            returns = np.append(returns, np.log(anchor_price / anchor))
        anchor = float(anchor_price)
    walk = walk_forward(prices, horizon) if evaluate else {"n": 0}
    k = walk.get("calibration_k", 1.0)
    fan = _apply_calibration(_raw_log_fan(returns, horizon), k)
    target = (pd.Timestamp(anchor_date) + pd.offsets.BDay(horizon)).date().isoformat()
    warnings = list(STANDING_WARNINGS)
    if walk["n"] and walk["raw_coverage80"] < 0.7:
        warnings.append(
            f"Uncalibrated 80% interval covered only {walk['raw_coverage80']:.0%} of past outcomes; "
            f"the fan was widened by x{k:.2f}."
        )
    return {
        "label": label,
        "horizon_trading_days": horizon,
        "target_date": target,
        "anchor_price": round(anchor, 2),
        "anchor_date": pd.Timestamp(anchor_date).date().isoformat(),
        "live_anchor": bool(live and anchor_price is not None),
        "method": ("ewma_vol_scaled_empirical" if horizon <= 5 else "empirical_unconditional_h_day")
                  + "+walk_forward_calibration",
        "calibration_k": round(k, 4),
        "quantile_prices": {f"p{int(q * 100)}": round(anchor * float(np.exp(v)), 2) for q, v in fan.items()},
        "walk_forward": {key: (round(val, 6) if isinstance(val, float) else val) for key, val in walk.items()},
        "evidence_status": "UNVALIDATED",
        "warnings": warnings,
    }


def promotion_status(resolved: list[dict[str, Any]]) -> dict[str, Any]:
    """Never automatic: at best a horizon becomes eligible for human review."""
    n = len(resolved)
    if n < PROMOTION_MIN_RESOLVED:
        return {"status": "NOT_PROMOTED", "resolved": n,
                "reason": f"needs at least {PROMOTION_MIN_RESOLVED} resolved forecasts"}
    coverage = float(np.mean([r["in_p10_p90"] for r in resolved]))
    low, high = PROMOTION_COVERAGE_RANGE
    if low <= coverage <= high:
        return {"status": "ELIGIBLE_FOR_HUMAN_REVIEW", "resolved": n, "coverage80": round(coverage, 3)}
    return {"status": "NOT_PROMOTED", "resolved": n, "coverage80": round(coverage, 3),
            "reason": "out-of-sample coverage outside 75-85%"}


def build_forecast(prices: pd.Series, *, live_price: float | None = None,
                   labels: tuple[str, ...] = tuple(HORIZONS), evaluate: bool = True) -> dict[str, Any]:
    """Full forecast document; the daily fan reacts to ``live_price`` when supplied."""
    horizons = []
    for label in labels:
        use_live = live_price if label == "1d" else None
        horizons.append(forecast_horizon(prices, label, anchor_price=use_live,
                                         live=use_live is not None, evaluate=evaluate))
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "experimental": True,
        "paper_only": True,
        "live_execution_allowed": False,
        "evidence_status": "UNVALIDATED",
        "banner": BANNER,
        "anchor": {"date": pd.Timestamp(prices.index[-1]).date().isoformat(), "close": round(float(prices.iloc[-1]), 2)},
        "horizons": horizons,
    }


def write_forecast(document: dict[str, Any], out_dir: str | Path) -> Path:
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "latest.json"
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
