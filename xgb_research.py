"""Deterministic XGBoost research experiment with purged walk-forward validation.

Executed by code, never by an LLM. The experiment asks one question: does a model on XAU/USD price
features plus lagged FRED rates add out-of-sample information over trivial baselines? The default
answer is NO_EDGE_DEMONSTRATED; nothing here is ever promoted automatically, and the result is
paper-only research evidence (UNVALIDATED).

Point-in-time rules:
- Features at session t use only data dated <= t; FRED series get one extra session of lag
  (published after the close) and are joined with an as-of (backward) merge.
- The label is the return from close t+1 to close t+1+h: the decision made at close t cannot be
  filled at the same close.
- Validation is expanding-window walk-forward; training rows whose label window overlaps the test
  block (purge = h+1 sessions) and a further embargo are removed. No shuffling, no tuning on test.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

HORIZON = 5  # sessions; matches the "1w" forecast horizon
EMBARGO = 5
N_SPLITS = 5
MIN_TRAIN = 750
COST_BPS = 7.0
FRED_SERIES = ("DFII10", "DGS10", "DGS2", "T10YIE")
EXPERIMENT_NAME = "xgb_5d_direction_purged_walk_forward"
PARAMS = dict(  # fixed in advance; deliberately small to limit overfitting; never tuned on test
    n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=20, reg_lambda=5.0, random_state=7, n_jobs=1, eval_metric="logloss",
)
FEATURES = (
    "ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "dfii10", "dfii10_chg_20", "dgs10_chg_20",
    "slope_10y_2y", "slope_chg_20", "t10yie", "t10yie_chg_20",
)


class ModelDataError(ValueError):
    pass


def _read_fred(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna().drop_duplicates("date", keep="last").sort_values("date")
    return frame.set_index("date")["value"]


def _read_gold(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    column = "datetime" if "datetime" in frame.columns else "date"
    frame["date"] = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.tz_localize(None)
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).drop_duplicates("date", keep="last").sort_values("date")
    return frame.set_index("date")["close"]


def build_dataset(gold: pd.Series, fred: dict[str, pd.Series], horizon: int = HORIZON) -> pd.DataFrame:
    """Features known at close t, plus the forward label (close t+1 -> close t+1+horizon)."""
    if len(gold) < MIN_TRAIN + 200:
        raise ModelDataError("not enough XAU/USD history for walk-forward validation")
    frame = pd.DataFrame({"close": gold})
    log_close = np.log(frame["close"])
    for lag in (1, 5, 20, 60):
        frame[f"ret_{lag}"] = log_close.diff(lag)
    frame["vol_20"] = log_close.diff().rolling(20).std()
    for name, series in fred.items():
        # One extra session of lag, then align to gold dates with an as-of (backward) join.
        lagged = series.shift(1)
        aligned = lagged.reindex(frame.index, method="ffill") if not lagged.empty else pd.Series(np.nan, index=frame.index)
        frame[name.lower()] = aligned
    frame["dfii10_chg_20"] = frame["dfii10"].diff(20)
    frame["dgs10_chg_20"] = frame["dgs10"].diff(20)
    frame["slope_10y_2y"] = frame["dgs10"] - frame["dgs2"]
    frame["slope_chg_20"] = frame["slope_10y_2y"].diff(20)
    frame["t10yie_chg_20"] = frame["t10yie"].diff(20)
    entry = frame["close"].shift(-1)
    frame["fwd_return"] = entry.shift(-horizon) / entry - 1.0
    frame["label"] = (frame["fwd_return"] > 0).astype(float).where(frame["fwd_return"].notna())
    return frame


def purged_walk_forward_splits(n: int, *, horizon: int = HORIZON, embargo: int = EMBARGO,
                               n_splits: int = N_SPLITS, min_train: int = MIN_TRAIN):
    """Yield (train_idx, test_idx). Train ends `horizon + 1 + embargo` sessions before the test block."""
    if n < min_train + n_splits * 20:
        raise ModelDataError("sample too small for the requested splits")
    block = (n - min_train) // n_splits
    gap = horizon + 1 + embargo
    for k in range(n_splits):
        start = min_train + k * block
        stop = n if k == n_splits - 1 else start + block
        train_end = start - gap
        if train_end < 100:
            continue
        yield np.arange(0, train_end), np.arange(start, stop)


def _model() -> Pipeline:
    return Pipeline([("clf", XGBClassifier(**PARAMS))])


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _strategy_stats(position: np.ndarray, fwd: np.ndarray, cost_bps: float) -> dict[str, float]:
    """Non-overlapping weekly bets (every `HORIZON`-th session) to avoid double-counting returns."""
    pos, ret = position[::HORIZON], fwd[::HORIZON]
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * ret - turnover * cost_bps / 10000.0
    sd = net.std(ddof=1) if len(net) > 1 else float("nan")
    sharpe = float(net.mean() / sd * math.sqrt(52)) if sd and sd > 0 else float("nan")
    equity = np.cumprod(1 + net)
    drawdown = float(np.max(1 - equity / np.maximum.accumulate(equity))) * 100 if len(net) else float("nan")
    return {"bets": int(len(net)), "net_return_pct": float((equity[-1] - 1) * 100) if len(net) else float("nan"),
            "annualized_sharpe": sharpe, "max_drawdown_pct": drawdown}


def collect_oof(usable: pd.DataFrame, splits, features: tuple[str, ...] = FEATURES) -> dict[str, Any]:
    """Out-of-fold predictions over the purged walk-forward splits (shared with system_evaluation)."""
    x = usable[list(features)].to_numpy(float)
    y, fwd = usable["label"].to_numpy(float), usable["fwd_return"].to_numpy(float)
    mom_sign = np.sign(usable["ret_20"].to_numpy(float))
    folds, p_all, y_all, fwd_all, base_all, mom_all, idx_all = [], [], [], [], [], [], []
    for train_idx, test_idx in splits:
        model = _model().fit(x[train_idx], y[train_idx])
        p = model.predict_proba(x[test_idx])[:, 1]
        prior = float(y[train_idx].mean())  # baseline: always predict the training base rate
        yt = y[test_idx]
        folds.append({
            "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
            "test_start": str(usable.index[test_idx[0]].date()), "test_end": str(usable.index[test_idx[-1]].date()),
            "brier_model": _brier(p, yt), "brier_base_rate": _brier(np.full_like(p, prior), yt),
            "accuracy_model": float(np.mean((p > 0.5) == (yt > 0.5))),
            "accuracy_base_rate": float(np.mean((prior > 0.5) == (yt > 0.5))),
        })
        p_all.append(p); y_all.append(yt); fwd_all.append(fwd[test_idx])
        base_all.append(np.full_like(p, prior)); mom_all.append(mom_sign[test_idx])
        idx_all.append(usable.index[test_idx])
    return {
        "folds": folds, "p": np.concatenate(p_all), "y": np.concatenate(y_all), "fwd": np.concatenate(fwd_all),
        "prior": np.concatenate(base_all), "mom": np.concatenate(mom_all),
        "dates": pd.DatetimeIndex(np.concatenate([i.values for i in idx_all])),
    }


def prepare_usable(input_dir: str | Path) -> tuple[pd.DataFrame, list]:
    root = Path(input_dir)
    gold = _read_gold(root / "XAU_USD.csv")
    fred = {name: _read_fred(root / f"{name}.csv") for name in FRED_SERIES}
    usable = build_dataset(gold, fred).dropna(subset=list(FEATURES) + ["label"]).copy()
    return usable, list(purged_walk_forward_splits(len(usable)))


def run_experiment(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    base: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME, "horizon_sessions": HORIZON, "paper_only": True,
        "live_execution_allowed": False, "evidence_status": "UNVALIDATED",
        "features": list(FEATURES), "params": PARAMS,
        "protocol": {"purge_sessions": HORIZON + 1, "embargo_sessions": EMBARGO, "splits": N_SPLITS,
                     "fred_extra_lag_sessions": 1, "label": "close[t+1] -> close[t+1+h]",
                     "tuning_on_test": False, "shuffle": False},
    }
    try:
        gold = _read_gold(root / "XAU_USD.csv")
        fred = {name: _read_fred(root / f"{name}.csv") for name in FRED_SERIES}
        data = build_dataset(gold, fred)
        usable = data.dropna(subset=list(FEATURES) + ["label"]).copy()
        splits = list(purged_walk_forward_splits(len(usable)))
    except (OSError, KeyError, ValueError) as exc:
        return {**base, "status": "BLOCKED", "blocking_reason": f"{type(exc).__name__}: {exc}"}
    if not splits:
        return {**base, "status": "BLOCKED", "blocking_reason": "no valid walk-forward split"}

    oof = collect_oof(usable, splits)
    folds, p, yt, fw = oof["folds"], oof["p"], oof["y"], oof["fwd"]
    prior, mom = oof["prior"], oof["mom"]
    skill = 1 - _brier(p, yt) / _brier(prior, yt)
    folds_better = sum(1 for f in folds if f["brier_model"] < f["brier_base_rate"])
    model_stats = _strategy_stats(np.where(p > 0.5, 1.0, -1.0), fw, COST_BPS)
    momentum_stats = _strategy_stats(np.where(mom == 0, 1.0, mom), fw, COST_BPS)
    buy_hold = _strategy_stats(np.ones_like(fw), fw, COST_BPS)
    verdict = "NO_EDGE_DEMONSTRATED"
    if skill > 0 and folds_better >= len(folds) - 1 and model_stats["annualized_sharpe"] > max(
        momentum_stats["annualized_sharpe"], buy_hold["annualized_sharpe"]
    ):
        verdict = "CANDIDATE_FOR_HUMAN_REVIEW"  # never automatic promotion
    return {
        **base, "status": "COMPUTED", "verdict": verdict,
        "oos_rows": int(len(yt)), "oos_period": [folds[0]["test_start"], folds[-1]["test_end"]],
        "brier_skill_vs_base_rate": float(skill), "logloss_model": _logloss(p, yt),
        "logloss_base_rate": _logloss(prior, yt), "folds_model_beats_base_rate": f"{folds_better}/{len(folds)}",
        "accuracy_model": float(np.mean((p > 0.5) == (yt > 0.5))),
        "up_rate_oos": float(yt.mean()),
        "strategy_weekly_bets_net_of_7bps": {"xgboost": model_stats, "momentum_20d_reference": momentum_stats,
                                             "buy_and_hold": buy_hold},
        "folds": folds,
        "caveats": ["Weekly sign strategy, long/short, no stops; drift in gold favours buy-and-hold.",
                    "Single instrument, ~5 folds: low statistical power; a candidate needs live paper confirmation.",
                    "FRED values are revised series; true point-in-time vintages are not used (ALFRED would be needed)."],
    }


def write_report(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    report = run_experiment(input_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "xgb_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    return report
