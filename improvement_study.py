"""Do candidate improvements to the forecast fans survive a strict out-of-sample test?

Candidates (all walk-forward, point-in-time, fixed ex ante, never tuned on the test sample):
  Volatility  V1 EWMA scale for every horizon (engine uses it only up to 1 week)
              V2 range-based (Garman-Klass) EWMA scale
              V3 HAR-style fixed-weight blend of 1/5/22-day variance (close returns)
              V4 the same blend on Garman-Klass variance
  Regime      R1 fan from historical windows that started in the same 12-month trend regime
              R2 50/50 shrinkage between R1 and the unconditional fan
Baseline: the current engine fan (`forecast_engine._raw_log_fan`).

Evidence rule: a candidate is only ACCEPTED_FOR_HUMAN_REVIEW when its pinball-loss gain over the
baseline is positive, significant after Bonferroni correction over every test in the family
(Diebold-Mariano with Newey-West variance), and positive in both halves of the sample.
Everything else is REJECTED, including candidates that look good before correction.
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

NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"
STEP = 5
LAM = 0.94
HAR_WEIGHTS = (0.2, 0.3, 0.5)  # 1-, 5-, 22-day variance; fixed in advance
HAR_WINDOWS = (1, 5, 22)
MIN_REGIME_WINDOWS = 250
ALPHA = 0.05
_N = NormalDist()


# ------------------------------------------------------------------ data
def read_ohlc(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    column = "datetime" if "datetime" in frame.columns else "date"
    frame["date"] = pd.to_datetime(frame[column], errors="coerce")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["date", "open", "high", "low", "close"])
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return frame.drop_duplicates("date", keep="last").sort_values("date").set_index("date")[["open", "high", "low", "close"]]


# ------------------------------------------------------------------ volatility estimators
def garman_klass_var(ohlc: pd.DataFrame) -> np.ndarray:
    """Daily Garman-Klass variance estimate per day (index = day, not return)."""
    o, h, l, c = (ohlc[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    var = 0.5 * np.log(h / l) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
    return np.maximum(var, 1e-10)


def ewma_from_var(var: np.ndarray, lam: float = LAM) -> np.ndarray:
    out = np.empty_like(var)
    out[0] = np.mean(var[: min(len(var), 60)]) or 1e-8
    for t in range(1, len(var)):
        out[t] = lam * out[t - 1] + (1 - lam) * var[t]
    return np.sqrt(out)


def har_sigma(var: np.ndarray) -> np.ndarray:
    """Fixed-weight blend of trailing mean variance over 1, 5 and 22 sessions (HAR-style)."""
    series = pd.Series(var)
    parts = [series.rolling(w, min_periods=1).mean().to_numpy() for w in HAR_WINDOWS]
    return np.sqrt(sum(w * p for w, p in zip(HAR_WEIGHTS, parts)))


def sigma_candidates(returns: np.ndarray, ohlc: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-return sigma arrays; sigma[i] only uses information through return i (day i+1)."""
    gk = garman_klass_var(ohlc)[1:]  # day i+1 belongs to return i
    n = len(returns)
    gk = gk[:n]
    r2 = returns ** 2
    return {
        "V1_ewma_all_horizons": fe.ewma_sigma(returns),
        "V2_garman_klass_ewma": ewma_from_var(gk),
        "V3_har_blend_close": har_sigma(r2),
        "V4_har_blend_garman_klass": har_sigma(gk),
    }


# ------------------------------------------------------------------ fans
def fan_from_sigma(returns: np.ndarray, sigma: np.ndarray, horizon: int) -> dict[float, float]:
    """Median-centred empirical fan of h-day returns standardised by the start-of-window sigma."""
    csum = np.concatenate([[0.0], np.cumsum(returns)])
    window = csum[horizon + 1:] - csum[1:-horizon] if horizon > 1 else returns[1:]
    scale_hist = sigma[:-horizon] * np.sqrt(horizon) if horizon > 1 else sigma[:-1]
    z = (window / scale_hist)[-fe.TRAILING_WINDOW:]
    z = z - np.median(z)
    scale = sigma[-1] * np.sqrt(horizon)
    return {q: float(np.quantile(z, q) * scale) for q in fe.QUANTILES}


def regime_fan(returns: np.ndarray, log_close: np.ndarray, horizon: int, *, shrink: float) -> dict[float, float]:
    """Fan from past windows that began in the same 12-month trend sign as today (R1: shrink=1)."""
    base = fe._raw_log_fan(returns, horizon)
    origin = len(returns)  # price index of the last known close
    if origin < 300:
        return base
    csum = np.concatenate([[0.0], np.cumsum(returns)])
    starts = np.arange(252, origin - horizon + 1)  # windows fully inside known data
    starts = starts[-fe.TRAILING_WINDOW:]
    trend_start = log_close[starts] - log_close[starts - 252]
    today = log_close[origin] - log_close[origin - 252]
    same = np.sign(trend_start) == np.sign(today)
    if same.sum() < MIN_REGIME_WINDOWS:
        return base
    window = (csum[starts + horizon] - csum[starts])[same]  # not median-centred: drift is the point
    cond = {q: float(np.quantile(window, q)) for q in fe.QUANTILES}
    return {q: shrink * cond[q] + (1 - shrink) * base[q] for q in fe.QUANTILES}


def _pinball(fan: dict[float, float], realized: float) -> float:
    total = 0.0
    for q, value in fan.items():
        diff = realized - value
        total += max(q * diff, (q - 1) * diff)
    return total / len(fan)


# ------------------------------------------------------------------ statistics
def diebold_mariano(diff: np.ndarray, lag: int) -> tuple[float, float]:
    """One-sided DM test that mean(diff) > 0 (candidate better). Newey-West variance."""
    n = len(diff)
    d = diff - diff.mean()
    var = float(np.dot(d, d) / n)
    for k in range(1, min(lag, n - 1) + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * float(np.dot(d[k:], d[:-k]) / n)
    if var <= 0:
        return 0.0, 0.5
    stat = float(diff.mean() / math.sqrt(var / n))
    return stat, float(1 - _N.cdf(stat))


def evaluate_horizon(prices: pd.Series, ohlc: pd.DataFrame, label: str, *, step: int = STEP) -> dict[str, Any]:
    horizon = fe.HORIZONS[label]
    values = prices.to_numpy(float)
    log_close = np.log(values)
    returns = fe._log_returns(prices)
    sig_all = sigma_candidates(returns, ohlc.reindex(prices.index).ffill())
    origins = list(range(fe.MIN_HISTORY, len(values) - 1 - horizon + 1, step))
    losses: dict[str, list[float]] = {"baseline": []}
    cover: dict[str, list[bool]] = {"baseline": []}
    for name in list(sig_all) + ["R1_same_trend_regime", "R2_regime_shrunk_50"]:
        losses[name], cover[name] = [], []
    for origin in origins:
        realized = float(log_close[origin + horizon] - log_close[origin])
        fans = {"baseline": fe._raw_log_fan(returns[:origin], horizon)}
        for name, sigma in sig_all.items():
            fans[name] = fan_from_sigma(returns[:origin], sigma[:origin], horizon)
        fans["R1_same_trend_regime"] = regime_fan(returns[:origin], log_close[:origin + 1], horizon, shrink=1.0)
        fans["R2_regime_shrunk_50"] = regime_fan(returns[:origin], log_close[:origin + 1], horizon, shrink=0.5)
        for name, fan in fans.items():
            losses[name].append(_pinball({q: values[origin] * math.exp(v) for q, v in fan.items()},
                                         values[origin] * math.exp(realized)))
            cover[name].append(fan[0.10] <= realized <= fan[0.90])
    base = np.array(losses["baseline"])
    lag = max(1, math.ceil(horizon / step) + 1)
    half = len(base) // 2
    out: dict[str, Any] = {"label": label, "n": len(base), "baseline_coverage80": round(float(np.mean(cover["baseline"])), 4),
                           "candidates": {}}
    for name, series in losses.items():
        if name == "baseline":
            continue
        cand = np.array(series)
        diff = base - cand  # positive = candidate better
        stat, p = diebold_mariano(diff, lag)
        out["candidates"][name] = {
            "pinball_gain_pct": round(float(diff.mean() / base.mean()) * 100, 3),
            "dm_stat": round(stat, 3), "p_one_sided": round(p, 5),
            "gain_first_half_pct": round(float(diff[:half].mean() / base[:half].mean()) * 100, 3),
            "gain_second_half_pct": round(float(diff[half:].mean() / base[half:].mean()) * 100, 3),
            "coverage80": round(float(np.mean(cover[name])), 4),
        }
    return out


def run_study(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    ohlc = read_ohlc(root / "XAU_USD.csv")
    prices = ohlc["close"]
    horizons = [evaluate_horizon(prices, ohlc, label) for label in fe.HORIZONS]
    tests = sum(len(h["candidates"]) for h in horizons)
    alpha = ALPHA / tests
    accepted, promising = [], []
    for h in horizons:
        for name, c in h["candidates"].items():
            c["significant_after_bonferroni"] = bool(c["p_one_sided"] < alpha)
            consistent = c["gain_first_half_pct"] > 0 and c["gain_second_half_pct"] > 0
            c["consistent_in_both_halves"] = bool(consistent)
            c["decision"] = ("ACCEPTED_FOR_HUMAN_REVIEW" if c["pinball_gain_pct"] > 0 and c["significant_after_bonferroni"] and consistent
                             else "REJECTED")
            row = {"horizon": h["label"], "candidate": name, "gain_pct": c["pinball_gain_pct"], "p": c["p_one_sided"]}
            if c["decision"] == "ACCEPTED_FOR_HUMAN_REVIEW":
                accepted.append(row)
            elif c["p_one_sided"] < ALPHA and c["pinball_gain_pct"] > 0:
                promising.append(row)  # nominally significant but not after correction / consistency
    return {
        "notice": NOTICE, "paper_only": True, "live_execution_allowed": False, "evidence_status": "UNVALIDATED",
        "data_period": [str(prices.index[0].date()), str(prices.index[-1].date())],
        "tests_in_family": tests, "bonferroni_alpha": round(alpha, 6), "horizons": horizons,
        "accepted": accepted, "nominally_significant_but_rejected": promising,
        "verdict": "IMPROVEMENT_CANDIDATES_FOUND" if accepted else "NO_IMPROVEMENT_SURVIVES_CORRECTION",
        "protocol": {"step_sessions": STEP, "loss": "pinball over P10/25/50/75/90 in price space",
                     "test": "Diebold-Mariano one-sided, Newey-West variance", "correction": "Bonferroni over the whole family",
                     "consistency": "gain must be positive in both halves of the sample", "tuned_on_test": False,
                     "har_weights_1_5_22": HAR_WEIGHTS},
    }


def render_markdown(r: dict[str, Any]) -> str:
    L = [f"# اختبار تحسينات المراوح — {r['data_period'][0]} إلى {r['data_period'][1]}", "", f"> {r['notice']}", "",
         f"**الحكم:** `{r['verdict']}` — عدد الاختبارات {r['tests_in_family']}، عتبة Bonferroni {r['bonferroni_alpha']}", "",
         "المقياس: مكسب خسارة Pinball مقابل مروحة المحرك الحالية (موجب = أفضل). p أحادي الطرف (Diebold-Mariano).", ""]
    names = list(r["horizons"][0]["candidates"])
    L.append("| المرشح | " + " | ".join(h["label"] for h in r["horizons"]) + " |")
    L.append("|---|" + "---|" * len(r["horizons"]))
    for name in names:
        cells = []
        for h in r["horizons"]:
            c = h["candidates"][name]
            mark = "✅" if c["decision"] == "ACCEPTED_FOR_HUMAN_REVIEW" else ("•" if c["p_one_sided"] < ALPHA and c["pinball_gain_pct"] > 0 else "")
            cells.append(f"{c['pinball_gain_pct']:+.2f}% (p={c['p_one_sided']:.3f}){mark}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "✅ مقبول للمراجعة البشرية؛ • دالّ اسمياً فقط لكنه سقط بعد التصحيح أو عدم الاتساق بين نصفي العينة.", ""]
    if r["accepted"]:
        L += ["## مقبول", ""] + [f"- {a['horizon']} / {a['candidate']}: {a['gain_pct']:+.2f}% (p={a['p']})" for a in r["accepted"]]
    else:
        L += ["لا مرشح نجا من تصحيح الاختبارات المتعددة؛ لا يُعتمد أي تغيير على المحرك."]
    return "\n".join(L) + "\n"


def write_study(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    report = run_study(input_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "improvement_study.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "improvement_study.md").write_text(render_markdown(report), encoding="utf-8")
    return report
