"""Do the extra series (dollar, VIX, FX, silver, CFTC positioning) add out-of-sample information?

Same protocol as xgb_research (purged walk-forward, fixed parameters, no tuning on test): the base
feature set is compared with the base set plus each extra group, scored by Brier loss on identical
out-of-fold rows with a Diebold-Mariano test and a Bonferroni correction over the variants.

Point-in-time: FRED extras get one extra session of lag; Twelve Data closes share gold's daily
timestamp; CFTC positions (Tuesday as-of, published Friday) become usable 4 calendar days after the
report date and never earlier. Missing series make the study report BLOCKED_DATA_MISSING, not a guess.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import xgb_research as xr
from improvement_study import diebold_mariano

NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"
COT_RELEASE_LAG_DAYS = 4
GROUPS: dict[str, tuple[str, ...]] = {
    "dollar": ("dxy_ret_20", "dxy_z_252"),
    "vix_fx": ("vix", "vix_chg_20", "eurusd_ret_20", "usdjpy_ret_20"),
    "silver": ("xag_ret_20", "gs_ratio_chg_20"),
    "cftc": ("cot_net_pct_oi", "cot_net_chg_4w", "cot_net_pct_rank_3y"),
}
REQUIRED_FILES = {
    "dollar": ("DTWEXBGS.csv",), "vix_fx": ("VIXCLS.csv", "EUR_USD.csv"),
    "silver": ("XAG_USD.csv",), "cftc": ("CFTC_GOLD_COT.csv",),
}


def _close_series(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    column = "datetime" if "datetime" in frame.columns else "date"
    frame["d"] = pd.to_datetime(frame[column], errors="coerce")
    frame["v"] = pd.to_numeric(frame["close" if "close" in frame.columns else "value"], errors="coerce")
    frame = frame.dropna(subset=["d", "v"]).drop_duplicates("d", keep="last").sort_values("d")
    return frame.set_index("d")["v"]


def _align(series: pd.Series, index: pd.DatetimeIndex, *, extra_lag: int) -> pd.Series:
    return series.shift(extra_lag).reindex(index, method="ffill")


def cot_features(path: Path, index: pd.DatetimeIndex) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).drop_duplicates("date", keep="last").sort_values("date")
    net = (pd.to_numeric(frame["mm_long"], errors="coerce") - pd.to_numeric(frame["mm_short"], errors="coerce")) \
        / pd.to_numeric(frame["open_interest"], errors="coerce")
    net.index = frame["date"].to_numpy()
    feats = pd.DataFrame({
        "cot_net_pct_oi": net,
        "cot_net_chg_4w": net.diff(4),
        "cot_net_pct_rank_3y": net.rolling(156, min_periods=52).apply(lambda w: float((w <= w[-1]).mean()), raw=True),
    })
    # Usable only after publication: shift the index to the release date, then as-of join.
    feats.index = feats.index + pd.Timedelta(days=COT_RELEASE_LAG_DAYS)
    feats = feats[~feats.index.duplicated(keep="last")].sort_index()
    return feats.reindex(index, method="ffill")


def build_extended(input_dir: Path, base: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Add whichever extra feature groups have their files; returns the frame and availability."""
    idx = base.index
    frame = base.copy()
    available = {g: all((input_dir / f).exists() for f in files) for g, files in REQUIRED_FILES.items()}
    # Yen: Twelve Data USD/JPY if archived, else FRED DEXJPUS (daily noon rate, one extra session of lag).
    jpy_file, jpy_lag = (("USD_JPY.csv", 0) if (input_dir / "USD_JPY.csv").exists() else ("DEXJPUS.csv", 1))
    available["vix_fx"] = available["vix_fx"] and (input_dir / jpy_file).exists()
    if available["dollar"]:
        s = _align(_close_series(input_dir / "DTWEXBGS.csv"), idx, extra_lag=1)
        frame["dxy_ret_20"] = np.log(s).diff(20)
        frame["dxy_z_252"] = (s - s.rolling(252).mean()) / s.rolling(252).std()
    if available["vix_fx"]:
        v = _align(_close_series(input_dir / "VIXCLS.csv"), idx, extra_lag=1)
        frame["vix"], frame["vix_chg_20"] = v, v.diff(20)
        for name, file, lag in (("eurusd_ret_20", "EUR_USD.csv", 0), ("usdjpy_ret_20", jpy_file, jpy_lag)):
            frame[name] = np.log(_align(_close_series(input_dir / file), idx, extra_lag=lag)).diff(20)
    if available["silver"]:
        ag = _align(_close_series(input_dir / "XAG_USD.csv"), idx, extra_lag=0)
        frame["xag_ret_20"] = np.log(ag).diff(20)
        frame["gs_ratio_chg_20"] = np.log(frame["close"] / ag).diff(20)
    if available["cftc"]:
        frame = frame.join(cot_features(input_dir / "CFTC_GOLD_COT.csv", idx))
    return frame, available


def run_extended_study(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    base_report: dict[str, Any] = {"notice": NOTICE, "paper_only": True, "live_execution_allowed": False,
                                   "evidence_status": "UNVALIDATED", "horizon_sessions": xr.HORIZON}
    try:
        gold = xr._read_gold(root / "XAU_USD.csv")
        fred = {n: xr._read_fred(root / f"{n}.csv") for n in xr.FRED_SERIES}
        data = xr.build_dataset(gold, fred)
    except (OSError, KeyError, ValueError) as exc:
        return {**base_report, "status": "BLOCKED", "blocking_reason": f"{type(exc).__name__}: {exc}"}
    extended, available = build_extended(root, data)
    present = [g for g, ok in available.items() if ok]
    if not present:
        missing = {g: list(f) for g, f in REQUIRED_FILES.items()}
        return {**base_report, "status": "BLOCKED_DATA_MISSING", "available_groups": {}, "required_files": missing,
                "next_step": "run the 'update-extra-series' job of the Verified Market Data Archive workflow"}
    variants: dict[str, tuple[str, ...]] = {"base": xr.FEATURES}
    for group in present:
        variants[f"base+{group}"] = xr.FEATURES + GROUPS[group]
    if len(present) > 1:
        variants["base+all_available"] = xr.FEATURES + tuple(c for g in present for c in GROUPS[g])
    all_cols = sorted({c for cols in variants.values() for c in cols})
    usable = extended.dropna(subset=all_cols + ["label"]).copy()
    try:
        splits = list(xr.purged_walk_forward_splits(len(usable)))
    except ValueError as exc:
        return {**base_report, "status": "BLOCKED", "blocking_reason": str(exc), "available_groups": available}
    oofs = {name: xr.collect_oof(usable, splits, cols) for name, cols in variants.items()}
    y = oofs["base"]["y"]
    prior = oofs["base"]["prior"]
    brier = lambda p: (p - y) ** 2  # noqa: E731
    base_loss = brier(oofs["base"]["p"])
    results, tests = {}, len(variants) - 1
    alpha = 0.05 / max(tests, 1)
    for name, oof in oofs.items():
        loss = brier(oof["p"])
        row = {"features": len(variants[name]), "brier_skill_vs_base_rate": round(float(1 - loss.mean() / brier(prior).mean()), 4),
               "folds_beating_base_rate": sum(1 for f in oof["folds"] if f["brier_model"] < f["brier_base_rate"])}
        if name != "base":
            stat, p = diebold_mariano(base_loss - loss, lag=xr.HORIZON)
            half = len(loss) // 2
            consistent = (base_loss[:half] - loss[:half]).mean() > 0 and (base_loss[half:] - loss[half:]).mean() > 0
            row.update({"gain_vs_base_features_pct": round(float((base_loss.mean() - loss.mean()) / base_loss.mean()) * 100, 3),
                        "p_one_sided": round(p, 5), "consistent_in_both_halves": bool(consistent)})
            row["decision"] = ("ACCEPTED_FOR_HUMAN_REVIEW" if row["brier_skill_vs_base_rate"] > 0 and p < alpha and consistent
                               else "REJECTED")
        results[name] = row
    accepted = [n for n, r in results.items() if r.get("decision") == "ACCEPTED_FOR_HUMAN_REVIEW"]
    return {**base_report, "status": "COMPUTED", "available_groups": available, "oos_rows": int(len(y)),
            "oos_period": [str(oofs["base"]["dates"][0].date()), str(oofs["base"]["dates"][-1].date())],
            "variants": results, "tests_in_family": tests, "bonferroni_alpha": round(alpha, 5), "accepted": accepted,
            "verdict": "FEATURE_CANDIDATES_FOUND" if accepted else "NO_FEATURE_GROUP_SURVIVES_CORRECTION",
            "protocol": {"cot_release_lag_days": COT_RELEASE_LAG_DAYS, "fred_extra_lag_sessions": 1,
                         "model": "same fixed XGBoost, purged walk-forward, no tuning on test"}}


def write_extended_study(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    report = run_extended_study(input_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "extended_features_study.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    return report
