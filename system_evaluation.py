"""Historical, point-in-time evaluation of what the system can actually claim.

Evaluated here (all deterministic, executed by code):
  1. Price forecasts: the quantile fans of forecast_engine, walk-forward with an out-of-sample
     calibration factor, against a plain normal-fan benchmark (coverage, pinball skill, median error).
  2. Direction: hit rates of simple predictors and of the purged-walk-forward XGBoost model against
     the always-up base rate, with a circular-shift null that preserves persistence.
  3. Decisions: win rates of the reference strategy's round trips and of the XGBoost weekly bets,
     plus how often the research RISK_GATE (15% drawdown) would have passed per calendar year.

Not evaluable historically (stated, not guessed): the LLM agents' judgements and the Event Analyst
register (no point-in-time archive of their outputs or of event feeds; an LLM also knows the past).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

import forecast_engine as fe
import xgb_research as xr
from backtest import RISK_DRAWDOWN_LIMIT_PCT, ROUND_TRIP_COST_BPS

NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"
STEP = 5
CAL_WINDOW = 240
CAL_MIN = 30
N_SHIFTS = 1000
SEED = 20261225
_NORMAL = NormalDist()


def wilson(successes: int, n: int, z: float = 1.96) -> list[float | None]:
    if n == 0:
        return [None, None]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


def _pinball_log(fan: dict[float, float], realized: float) -> float:
    total = 0.0
    for q, value in fan.items():
        diff = realized - value
        total += max(q * diff, (q - 1) * diff)
    return total / len(fan)


# ------------------------------------------------------------------ 1. price forecasts
def forecast_rows(prices: pd.Series, label: str, *, step: int = STEP) -> pd.DataFrame:
    """One row per origin; each row may only use prices up to that origin (calibration: resolved only)."""
    horizon = fe.HORIZONS[label]
    values = prices.to_numpy(float)
    returns = fe._log_returns(prices)
    last = len(values) - 1 - horizon
    origins = list(range(fe.MIN_HISTORY, last + 1, step))
    rows, ratios = [], []  # ratios: (origin, |realized|/halfwidth) for out-of-sample calibration
    for origin in origins:
        fan = fe._raw_log_fan(returns[:origin], horizon)
        realized = float(np.log(values[origin + horizon] / values[origin]))
        half = (fan[0.90] - fan[0.10]) / 2
        resolved = [r for (o, r) in ratios if o + horizon <= origin][-CAL_WINDOW:]
        k = float(min(max(np.quantile(resolved, 0.80), 0.5), 2.0)) if len(resolved) >= CAL_MIN else 1.0
        cal = {q: v * k for q, v in fan.items()}
        trailing = returns[max(0, origin - 252):origin]
        sigma_b = float(np.std(trailing, ddof=1)) * math.sqrt(horizon)
        bench = {q: _NORMAL.inv_cdf(q) * sigma_b for q in fe.QUANTILES}
        drift = float(np.mean(trailing)) * horizon
        rows.append({
            "date": prices.index[origin], "realized": realized, "k": k,
            "cov80_raw": fan[0.10] <= realized <= fan[0.90], "cov50_raw": fan[0.25] <= realized <= fan[0.75],
            "cov80_cal": cal[0.10] <= realized <= cal[0.90], "cov50_cal": cal[0.25] <= realized <= cal[0.75],
            "pin_raw": _pinball_log(fan, realized), "pin_cal": _pinball_log(cal, realized),
            "pin_bench": _pinball_log(bench, realized),
            "err_nochange": abs(realized), "err_drift": abs(realized - drift),
        })
        ratios.append((origin, abs(realized) / max(half, 1e-12)))
    return pd.DataFrame(rows)


def forecast_walk_forward(prices: pd.Series, label: str, *, step: int = STEP) -> dict[str, Any]:
    horizon = fe.HORIZONS[label]
    frame = forecast_rows(prices, label, step=step)
    if frame.empty:
        return {"label": label, "n": 0}
    n = len(frame)
    eff = float(n) if horizon <= step else max(1.0, n * step / horizon)  # origins overlap above `step` sessions

    def share(col: str) -> float:
        return round(float(frame[col].mean()), 4)

    by_period = {}
    for name, part in frame.groupby(pd.cut(frame["date"].dt.year, [0, 2018, 2022, 3000], labels=["<=2018", "2019-2022", ">=2023"]), observed=True):
        by_period[str(name)] = {"n": int(len(part)), "coverage80_calibrated": round(float(part["cov80_cal"].mean()), 4)}
    return {
        "label": label, "horizon_sessions": horizon, "n": n, "effective_independent_n": round(eff, 1),
        "period": [str(frame["date"].iloc[0].date()), str(frame["date"].iloc[-1].date())],
        "coverage80_raw": share("cov80_raw"), "coverage80_calibrated_oos": share("cov80_cal"),
        "coverage50_raw": share("cov50_raw"), "coverage50_calibrated_oos": share("cov50_cal"),
        "coverage80_calibrated_ci95": wilson(int(frame["cov80_cal"].sum()), n),
        "pinball_skill_raw_vs_normal_benchmark": round(1 - frame["pin_raw"].mean() / frame["pin_bench"].mean(), 4),
        "pinball_skill_calibrated_vs_normal_benchmark": round(1 - frame["pin_cal"].mean() / frame["pin_bench"].mean(), 4),
        "median_abs_error_no_change_pct": round(float(frame["err_nochange"].mean()) * 100, 3),
        "median_abs_error_trailing_drift_pct": round(float(frame["err_drift"].mean()) * 100, 3),
        "coverage80_calibrated_by_period": by_period,
    }


# ------------------------------------------------------------------ 2. direction
def _circular_p_value(pred: np.ndarray, realized: np.ndarray, statistic, *, rng: np.random.Generator) -> float:
    """P(null >= observed) where the null circularly shifts predictions (keeps their persistence)."""
    observed = statistic(pred, realized)
    n = len(pred)
    lo = max(10, n // 20)
    null = [statistic(np.roll(pred, int(rng.integers(lo, n - lo))), realized) for _ in range(N_SHIFTS)]
    return float((1 + sum(1 for v in null if v >= observed)) / (1 + N_SHIFTS))


def _hit(pred: np.ndarray, realized: np.ndarray) -> float:
    mask = pred != 0
    return float(np.mean(np.sign(realized[mask]) == pred[mask])) if mask.any() else float("nan")


def direction_study(prices: pd.Series, *, step: int = STEP) -> tuple[list[dict[str, Any]], int]:
    values = prices.to_numpy(float)
    rng = np.random.default_rng(SEED)
    results: list[dict[str, Any]] = []
    for label in ("1d", "1w", "1m", "3m"):
        h = fe.HORIZONS[label]
        origins = np.arange(fe.MIN_HISTORY, len(values) - 1 - h, step)
        realized = np.array([values[o + h] / values[o] - 1 for o in origins])
        mom = np.array([np.sign(values[o] / values[o - 20] - 1) for o in origins])
        trend = np.array([np.sign(values[o] / values[o - 252] - 1) for o in origins])
        base_hit = float(np.mean(realized > 0))
        for name, pred in (("momentum_20d", mom), ("trend_12m", trend)):
            n = int((pred != 0).sum())
            hit = _hit(pred, realized)
            results.append({
                "horizon": label, "predictor": name, "n": n, "hit_rate": round(hit, 4),
                "hit_rate_ci95": wilson(int(round(hit * n)), n), "always_up_hit_rate": round(base_hit, 4),
                "edge_vs_always_up": round(hit - base_hit, 4),
                "p_value_vs_shifted_null": round(_circular_p_value(pred, realized, _hit, rng=rng), 4),
            })
    return results, len(results)


# ------------------------------------------------------------------ 3. decisions
def _positions(prices: pd.Series, lookback: int = 20) -> tuple[pd.Series, pd.Series]:
    ret = prices.pct_change()
    pos = np.sign(prices.pct_change(lookback)).shift(1).fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())
    net = pos * ret - turnover * ROUND_TRIP_COST_BPS / 10000.0
    return pos, net.fillna(0.0)


def trade_stats(prices: pd.Series) -> dict[str, Any]:
    pos, net = _positions(prices)
    run_id = (pos != pos.shift()).cumsum()
    trades = []
    for _, group in net.groupby(run_id):
        direction = pos.loc[group.index[0]]
        if direction == 0:
            continue
        trades.append({"start": group.index[0], "ret": float(np.prod(1 + group.to_numpy()) - 1)})
    returns = np.array([t["ret"] for t in trades])
    wins = int((returns > 0).sum())
    gross_win, gross_loss = returns[returns > 0].sum(), -returns[returns < 0].sum()
    arr = net.to_numpy()
    sharpe = float(arr.mean() / arr.std(ddof=1) * math.sqrt(252)) if arr.std(ddof=1) > 0 else float("nan")
    rng = np.random.default_rng(SEED + 1)
    pos_arr, ret_arr = pos.to_numpy(), prices.pct_change().fillna(0.0).to_numpy()

    def total(shifted: np.ndarray) -> float:
        turn = np.abs(np.diff(np.concatenate([[0.0], shifted])))
        return float(np.sum(shifted * ret_arr - turn * ROUND_TRIP_COST_BPS / 10000.0))

    observed = total(pos_arr)
    lo = max(60, len(pos_arr) // 20)
    null = [total(np.roll(pos_arr, int(rng.integers(lo, len(pos_arr) - lo)))) for _ in range(N_SHIFTS)]
    return {
        "round_trips": len(returns), "win_rate": round(wins / len(returns), 4), "win_rate_ci95": wilson(wins, len(returns)),
        "avg_win_pct": round(float(returns[returns > 0].mean()) * 100, 2) if wins else None,
        "avg_loss_pct": round(float(returns[returns < 0].mean()) * 100, 2) if wins < len(returns) else None,
        "profit_factor": round(float(gross_win / gross_loss), 3) if gross_loss > 0 else None,
        "expectancy_per_trade_pct": round(float(returns.mean()) * 100, 3),
        "annualized_sharpe_net": round(sharpe, 3),
        "p_value_total_return_vs_shifted_null": round(float((1 + sum(1 for v in null if v >= observed)) / (1 + N_SHIFTS)), 4),
    }


def yearly_risk_gate(prices: pd.Series) -> dict[str, Any]:
    _, net = _positions(prices)
    rows = []
    for year, part in net.groupby(net.index.year):
        if len(part) < 200 or year < prices.index[0].year + 1:
            continue
        equity = (1 + part).cumprod()
        dd = float((1 - equity / equity.cummax()).max() * 100)
        rows.append({"year": int(year), "net_return_pct": round(float(equity.iloc[-1] - 1) * 100, 2),
                     "max_drawdown_pct": round(dd, 2), "risk_gate_would_pass": dd <= RISK_DRAWDOWN_LIMIT_PCT})
    passed = sum(1 for r in rows if r["risk_gate_would_pass"])
    profitable = sum(1 for r in rows if r["net_return_pct"] > 0)
    both = sum(1 for r in rows if r["risk_gate_would_pass"] and r["net_return_pct"] > 0)
    return {"limit_pct": RISK_DRAWDOWN_LIMIT_PCT, "years": rows, "years_total": len(rows),
            "years_risk_gate_pass": passed, "years_profitable": profitable, "years_both": both}


def xgb_decisions(input_dir: str | Path) -> dict[str, Any]:
    usable, splits = xr.prepare_usable(input_dir)
    oof = xr.collect_oof(usable, splits)
    p, fwd, y = oof["p"], oof["fwd"], oof["y"]
    pos = np.where(p > 0.5, 1.0, -1.0)[::xr.HORIZON]
    ret = fwd[::xr.HORIZON]
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = pos * ret - turnover * ROUND_TRIP_COST_BPS / 10000.0
    wins = int((net > 0).sum())
    n = len(net)
    longs = ret > 0
    rng = np.random.default_rng(SEED + 2)
    p_val = _circular_p_value(pos, ret, lambda a, b: float(np.mean(a * b)), rng=rng)
    return {"weekly_decisions": n, "win_rate_net": round(wins / n, 4), "win_rate_ci95": wilson(wins, n),
            "always_long_win_rate": round(float(longs.mean()), 4),
            "mean_net_return_per_bet_pct": round(float(net.mean()) * 100, 3),
            "p_value_mean_return_vs_shifted_null": round(p_val, 4),
            "oos_period": [str(oof["dates"][0].date()), str(oof["dates"][-1].date())]}


# ------------------------------------------------------------------ assembly
def run_evaluation(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    prices = fe.load_prices(root / "XAU_USD.csv")
    forecasts = [forecast_walk_forward(prices, label) for label in fe.HORIZONS]
    direction, n_direction_tests = direction_study(prices)
    trades = trade_stats(prices)
    gate = yearly_risk_gate(prices)
    try:
        xgb = xgb_decisions(root)
        xgb_report = xr.run_experiment(root)
    except (OSError, ValueError, KeyError) as exc:
        xgb, xgb_report = {"status": "BLOCKED", "blocking_reason": str(exc)}, {}
    n_tests = n_direction_tests + 2  # + reference strategy + xgboost decisions
    alpha = 0.05 / n_tests  # Bonferroni across every edge claim made above
    claims = [r for r in direction if r["p_value_vs_shifted_null"] < alpha and r["edge_vs_always_up"] > 0]
    if trades["p_value_total_return_vs_shifted_null"] < alpha:
        claims.append({"predictor": "reference_strategy"})
    if xgb.get("p_value_mean_return_vs_shifted_null", 1) < alpha:
        claims.append({"predictor": "xgboost_weekly"})
    return {
        "notice": NOTICE, "paper_only": True, "live_execution_allowed": False, "evidence_status": "UNVALIDATED",
        "data_period": [str(prices.index[0].date()), str(prices.index[-1].date())], "sessions": int(len(prices)),
        "price_forecasts": forecasts, "direction": direction, "reference_strategy": trades,
        "reference_strategy_by_year": gate, "xgboost_decisions": xgb,
        "xgboost_summary": {k: xgb_report.get(k) for k in ("verdict", "brier_skill_vs_base_rate", "folds_model_beats_base_rate", "accuracy_model", "up_rate_oos")},
        "multiple_testing": {"tests": n_tests, "bonferroni_alpha": round(alpha, 5)},
        "edge_claims_surviving_correction": claims,
        "overall": "EDGE_CANDIDATES_FOUND" if claims else "NO_DEMONSTRATED_PREDICTIVE_EDGE",
        "not_evaluable": ["LLM agent judgements (no point-in-time archive; the model knows the past)",
                          "Event Analyst register (no historical event feed or archived outputs)"],
        "caveats": ["Overlapping origins for horizons above 1 week: see effective_independent_n.",
                    "Single instrument; gold's long uptrend inflates always-up and buy-and-hold benchmarks.",
                    "FRED series are revised values (no ALFRED vintages)."],
    }


def render_markdown(r: dict[str, Any]) -> str:
    """Arabic summary of the evaluation (numbers come straight from the JSON report)."""
    L = [f"# تقييم تاريخي للنظام — {r['data_period'][0]} إلى {r['data_period'][1]}", "", f"> {r['notice']}", "",
         f"**الحكم العام:** `{r['overall']}`  (اختبارات: {r['multiple_testing']['tests']}، عتبة Bonferroni: {r['multiple_testing']['bonferroni_alpha']})", "",
         "## 1) دقة مراوح الأسعار (تحقق تقدّمي، معايرة خارج العينة)", "",
         "| الأفق | الأصول المستقلة | تغطية 80% خام | تغطية 80% معايَرة | تغطية 50% معايَرة | مهارة Pinball مقابل مروحة طبيعية | خطأ بلا تغيير % | خطأ بانجراف % |",
         "|---|---|---|---|---|---|---|---|"]
    for f in r["price_forecasts"]:
        if f.get("n"):
            L.append(f"| {f['label']} | {f['effective_independent_n']} | {f['coverage80_raw']:.0%} | {f['coverage80_calibrated_oos']:.0%} | "
                     f"{f['coverage50_calibrated_oos']:.0%} | {f['pinball_skill_calibrated_vs_normal_benchmark']:+.1%} | "
                     f"{f['median_abs_error_no_change_pct']} | {f['median_abs_error_trailing_drift_pct']} |")
    L += ["", "## 2) اتجاه السعر: نسبة الإصابة مقابل «دائماً صاعد»", "",
          "| الأفق | المتنبئ | الإصابة | CI 95% | دائماً صاعد | الفرق | p |", "|---|---|---|---|---|---|---|"]
    for d in r["direction"]:
        L.append(f"| {d['horizon']} | {d['predictor']} | {d['hit_rate']:.1%} | {d['hit_rate_ci95']} | {d['always_up_hit_rate']:.1%} | "
                 f"{d['edge_vs_always_up']:+.1%} | {d['p_value_vs_shifted_null']} |")
    t, x, g = r["reference_strategy"], r["xgboost_decisions"], r["reference_strategy_by_year"]
    L += ["", "## 3) نسبة قرارات الاستثمار الناجحة", "",
          f"- **الاستراتيجية المرجعية (زخم 20 يوماً):** {t['round_trips']} صفقة، نسبة النجاح {t['win_rate']:.1%} (CI {t['win_rate_ci95']})، "
          f"عامل الربح {t['profit_factor']}، توقع الصفقة {t['expectancy_per_trade_pct']}%، Sharpe {t['annualized_sharpe_net']}، p={t['p_value_total_return_vs_shifted_null']}",
          f"- **XGBoost (قرارات أسبوعية خارج العينة):** {x.get('weekly_decisions')} قراراً، نسبة النجاح الصافية {x.get('win_rate_net', 0):.1%} "
          f"(CI {x.get('win_rate_ci95')}) مقابل {x.get('always_long_win_rate', 0):.1%} لمن يشتري دائماً، p={x.get('p_value_mean_return_vs_shifted_null')}",
          f"- **بوابة المخاطر (سحب ≤ {g['limit_pct']:.0f}%) لو طُبقت سنوياً:** نجحت في {g['years_risk_gate_pass']} من {g['years_total']} سنة؛ "
          f"سنوات رابحة {g['years_profitable']}؛ رابحة وضمن الحد معاً {g['years_both']}.", "",
          "## غير قابل للتقييم تاريخياً", ""] + [f"- {item}" for item in r["not_evaluable"]] + ["", "## تحفظات", ""] + [f"- {c}" for c in r["caveats"]]
    return "\n".join(L) + "\n"


def write_evaluation(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    report = run_evaluation(input_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "evaluation_report.md").write_text(render_markdown(report), encoding="utf-8")
    return report
