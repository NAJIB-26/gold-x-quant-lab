"""Streamlit tab for the research-only probabilistic gold forecast."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import tempfile

from forecast_accuracy import ledger_rows, pending_rows, summarize
from forecast_engine import BANNER, ForecastDataError, build_forecast, load_prices

HORIZON_NAMES = {"1d": "يومي (جلسة)", "1w": "5 جلسات", "1m": "شهري", "3m": "ربع سنوي", "6m": "نصف سنوي", "12m": "سنوي"}


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_forecast(path: str, mtime: float, live_price: float | None) -> dict:
    return build_forecast(load_prices(path), live_price=live_price)


def forecast_table(document: dict) -> pd.DataFrame:
    rows = []
    for item in document["horizons"]:
        q = item["quantile_prices"]
        walk = item.get("walk_forward", {})
        rows.append({
            "الأفق": HORIZON_NAMES.get(item["label"], item["label"]),
            "تاريخ الهدف": item["target_date"],
            "P10": q["p10"], "P25": q["p25"], "الوسيط (بلا تغيير)": q["p50"],
            "P75": q["p75"], "P90": q["p90"],
            "تغطية 80% تاريخياً": f"{walk['raw_coverage80']:.0%}" if walk.get("n") else "—",
            "معامل المعايرة": item["calibration_k"],
            "الحالة": item["evidence_status"],
        })
    return pd.DataFrame(rows)


def latest_event_aggregate(artifacts_root: Path) -> tuple[dict, str] | None:
    """Newest saved event register that carries an aggregate (PASS only), with its run id."""
    import json

    candidates = []
    for path in Path(artifacts_root).glob("checkpoints/*/events/event_register.json"):
        try:
            candidates.append((path.stat().st_mtime, path))
        except OSError:
            continue
    for _, path in sorted(candidates, reverse=True):
        try:
            register = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if register.get("status") == "PASS" and isinstance(register.get("aggregate"), dict):
            return register["aggregate"], path.parents[1].name
    return None


def render_forecast_tab(input_dir: Path) -> None:
    st.subheader("Price Forecasts — Probabilistic Fan (Experimental)")
    st.error(BANNER)
    path = Path(input_dir) / "XAU_USD.csv"
    if not path.exists():
        st.info("لا توجد بيانات XAU_USD محلية بعد؛ حمّل الأرشيف أو أدخل البيانات يدوياً أولاً.")
        return
    use_live = st.checkbox(
        "تجربة سعر حي/يدوي للتوقع اليومي فقط (لا يُسجَّل في سجل التوقعات)", key="fc_use_live"
    )
    live_price = None
    if use_live:
        live_price = st.number_input("السعر الحالي XAU/USD", min_value=1.0, value=3500.0, step=1.0, key="fc_live")
    try:
        document = _cached_forecast(str(path), path.stat().st_mtime, live_price)
    except (ForecastDataError, OSError) as exc:
        st.warning(f"تعذر بناء التوقع: {exc}")
        return
    anchor = document["anchor"]
    st.caption(f"آخر إغلاق موثق: {anchor['date']} · ${anchor['close']:,.2f}. الوسيط يساوي السعر الحالي: لا توجد ميزة مثبتة في توقع الاتجاه.")
    st.dataframe(forecast_table(document), use_container_width=True, hide_index=True)
    found = latest_event_aggregate(Path(input_dir).parent)
    if found and st.checkbox(
        "إظهار مروحة معدّلة بتقلب الأحداث (تجريبي؛ الوسيط لا يتحرك أبداً ولا تُسجَّل)", key="fc_event_overlay"
    ):
        from event_impact import apply_event_overlay

        overlay = apply_event_overlay(document, found[0])
        st.caption(f"سجل الأحداث من التشغيل {found[1]} — تقدير ذاتي غير متحقَّق منه، يوسّع المروحة فقط.")
        table = forecast_table(overlay)
        table.insert(1, "مضاعف التقلب", [h["event_overlay"]["vol_multiplier"] for h in overlay["horizons"]])
        st.dataframe(table, use_container_width=True, hide_index=True)
    chart = pd.DataFrame({
        item["label"]: {name: item["quantile_prices"][name] for name in ("p10", "p25", "p50", "p75", "p90")}
        for item in document["horizons"]
    }).T
    st.line_chart(chart)
    with st.expander("المنهج والتحذيرات", expanded=False):
        st.markdown(
            "- اليومي: تقلب EWMA مع بواقٍ مقيسة تجريبياً، ويتفاعل مع السعر الحي.\n"
            "- الشهري فما فوق: توزيع تاريخي غير مشروط لعوائد الأفق، مركّز على الوسيط.\n"
            "- كل مروحة تُعاير بعامل مبني على اختبار تقدمي (walk-forward) لتقترب تغطية 80% من 80%.\n"
            "- الحالة UNVALIDATED حتى تتراكم توقعات محلولة خارج العينة؛ الترقية لا تكون تلقائياً أبداً."
        )
        for warning in document["horizons"][0]["warnings"]:
            st.write("• " + warning)
    render_accuracy_section()


@st.cache_data(ttl=600, show_spinner=False)
def _remote_registry() -> tuple[str | None, str]:
    """Download the registry from the private archive into a temp dir; returns (path, status)."""
    try:
        import forecast_store
        target = Path(tempfile.mkdtemp(prefix="forecast_registry_"))
        fetched = forecast_store.pull_registry(target)
    except Exception as exc:  # noqa: BLE001 - shown to the operator without secrets
        return None, f"تعذر قراءة سجل التوقعات من الأرشيف: {type(exc).__name__}"
    if not fetched:
        return None, "لم يُنشر سجل التوقعات بعد؛ يبدأ التراكم عند أول تشغيل ليومية نشر التوقعات."
    return str(target), "OK"


def ledger_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "الأفق": HORIZON_NAMES.get(r["label"], r["label"]),
        "المصدر": "حي" if r["source"] == "LIVE" else "استرجاعي",
        "تاريخ التوقع": r["anchor_date"], "تاريخ الهدف": r["target_date"],
        "توقع (وسيط)": r["forecast_p50"], "P10": r["forecast_p10"], "P90": r["forecast_p90"],
        "السعر الفعلي": r["realized_price"], "تاريخ السعر الفعلي": r["realized_date"],
        "الخطأ": r["error"], "الخطأ %": r["abs_pct_error"],
        "داخل P10–P90": "نعم" if r["in_p10_p90"] else "لا",
    } for r in rows])


def render_accuracy_section() -> None:
    st.divider()
    st.subheader("سجل دقة التوقعات — التوقع مقابل السعر الفعلي")
    st.caption(
        "كل توقع يُحفظ مرة واحدة ثم يُقارن بالإغلاق الفعلي عند بلوغ تاريخ هدفه. "
        "السجل «الاسترجاعي» توقعات أُعيد بناؤها من بيانات سابقة فقط لبدء الإحصاء، ولا تدخل في أي ترقية."
    )
    path, status = _remote_registry()
    if path is None:
        st.info(status)
        return
    rows = ledger_rows(path)
    pending = pending_rows(path)
    if not rows:
        st.info("لا توجد توقعات محلولة بعد.")
    else:
        summary = pd.DataFrame(summarize(rows)).rename(columns={
            "source": "المصدر", "label": "الأفق", "resolved": "المحلول",
            "coverage80": "تغطية P10–P90", "coverage50": "تغطية P25–P75",
            "mape_pct": "متوسط الخطأ %", "bias": "الانحياز", "mean_pinball": "Pinball"})
        st.dataframe(summary, use_container_width=True, hide_index=True)
        horizon = st.selectbox("الأفق", ["الكل"] + list(HORIZON_NAMES), key="fc_ledger_h")
        source = st.selectbox("المصدر", ["الكل", "LIVE", "BACKFILL"], key="fc_ledger_s")
        shown = [r for r in rows if (horizon == "الكل" or r["label"] == horizon)
                 and (source == "الكل" or r["source"] == source)]
        st.dataframe(ledger_table(shown[-200:][::-1]), use_container_width=True, hide_index=True)
        csv_path = Path(path) / "accuracy_ledger.csv"
        if csv_path.exists():
            st.download_button("تنزيل سجل الدقة (CSV)", csv_path.read_bytes(),
                               file_name="accuracy_ledger.csv", mime="text/csv")
    if pending:
        with st.expander(f"توقعات قيد الانتظار ({len(pending)})", expanded=False):
            st.dataframe(pd.DataFrame(pending[-200:][::-1]), use_container_width=True, hide_index=True)
