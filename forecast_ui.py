"""Streamlit tab for the research-only probabilistic gold forecast."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from forecast_engine import BANNER, ForecastDataError, build_forecast, load_prices

HORIZON_NAMES = {"1d": "يومي", "1m": "شهري", "3m": "ربع سنوي", "6m": "نصف سنوي", "12m": "سنوي"}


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
