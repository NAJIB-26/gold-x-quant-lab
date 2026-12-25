"""Streamlit section showing the Event Analyst register and the XGBoost experiment of a run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

NOTICE = "مخرجات المختبر تجريبية للاختبار فقط — ليست نصيحة استثمارية ولا إشارة تنفيذ"


def run_dirs(artifacts_root: Path) -> list[Path]:
    """Run directories, newest first. Streamlit writes <root>/<run>, main.py <root>/checkpoints/<run>."""
    root = Path(artifacts_root)
    found = [p for pattern in ("streamlit_*", "checkpoints/*") for p in root.glob(pattern) if p.is_dir()]

    def mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    return sorted(found, key=mtime, reverse=True)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_event_stage(run_dir: Path) -> dict[str, Any] | None:
    """The Event Analyst stage output (PASS register or the BLOCKED record with its reason)."""
    checkpoint = _read_json(Path(run_dir) / "checkpoints" / "03_event_analyst.json")
    output = (checkpoint or {}).get("output")
    return output if isinstance(output, dict) else None


def load_xgb_report(run_dir: Path) -> dict[str, Any] | None:
    return _read_json(Path(run_dir) / "model" / "xgb_report.json")


def latest_with(artifacts_root: Path, loader) -> tuple[Path, dict[str, Any]] | None:
    for directory in run_dirs(artifacts_root):
        data = loader(directory)
        if data:
            return directory, data
    return None


def event_table(events: list[dict[str, Any]]) -> pd.DataFrame:
    columns = ["event_type", "title", "impact_coefficient", "volatility_adjustment_pct", "horizon",
               "confidence", "priced_in", "phase", "rationale", "source_ref"]
    return pd.DataFrame([{c: e.get(c) for c in columns} for e in events], columns=columns)


def aggregate_table(aggregate: dict[str, Any]) -> pd.DataFrame:
    rows = [{"horizon": h, **info} for h, info in (aggregate or {}).get("by_horizon", {}).items()]
    return pd.DataFrame(rows)


def fold_table(report: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(report.get("folds", []))


def strategy_table(report: dict[str, Any]) -> pd.DataFrame:
    stats = report.get("strategy_weekly_bets_net_of_7bps", {})
    return pd.DataFrame([{"strategy": name, **values} for name, values in stats.items()])


def render_event_section(artifacts_root: Path) -> None:
    st.subheader("Event Analyst — سجل الأحداث (آخر تشغيل)")
    found = latest_with(artifacts_root, load_event_stage)
    if not found:
        st.info("لا يوجد سجل أحداث بعد؛ شغّل الوكلاء أولاً.")
        return
    run_dir, stage = found
    st.caption(f"التشغيل: {run_dir.name} · الحالة: {stage.get('status')} · {NOTICE}")
    st.write(stage.get("summary", ""))
    if stage.get("status") != "PASS":
        st.warning("طبقة الأحداث غير متاحة في هذا التشغيل؛ التوقعات تعمل بدونها. الأسباب:")
        st.write(stage.get("blocking_reasons") or ["غير مذكور"])
        excerpt = (stage.get("metrics") or {}).get("raw_reply_excerpt")
        if excerpt:
            st.caption("بداية رد النموذج (للتشخيص):")
            st.code(excerpt, language="text")
        return
    events = stage.get("events") or []
    if events:
        st.dataframe(event_table(events), width="stretch", hide_index=True)
    else:
        st.info("لم يحدد الوكيل أحداثاً مؤثرة على الذهب.")
    aggregate = stage.get("aggregate")
    if aggregate:
        st.caption("التجميع الحتمي لكل أفق: يوسّع المروحة فقط ولا يحرّك الوسيط (تقدير ذاتي غير متحقَّق منه).")
        st.dataframe(aggregate_table(aggregate), width="stretch", hide_index=True)


def render_xgb_section(artifacts_root: Path) -> None:
    st.subheader("XGBoost — تجربة بحثية (آخر تشغيل)")
    found = latest_with(artifacts_root, load_xgb_report)
    if not found:
        st.info("لا يوجد تقرير نموذج بعد؛ يُحسب عند تشغيل مرحلة Quant.")
        return
    run_dir, report = found
    st.caption(f"التشغيل: {run_dir.name} · {NOTICE}")
    if report.get("status") != "COMPUTED":
        st.warning(f"لم تُحسب التجربة: {report.get('blocking_reason')}")
        return
    verdict = report["verdict"]
    (st.success if verdict == "CANDIDATE_FOR_HUMAN_REVIEW" else st.error)(
        f"الحكم: {verdict} — لا يُرقّى تلقائياً أبداً (UNVALIDATED)"
    )
    left, middle, right = st.columns(3)
    left.metric("مهارة Brier مقابل معدل الصعود", f"{report['brier_skill_vs_base_rate']:.3f}")
    middle.metric("طيّات يتفوق فيها النموذج", report["folds_model_beats_base_rate"])
    right.metric("دقة النموذج / معدل الصعود", f"{report['accuracy_model']:.1%} / {report['up_rate_oos']:.1%}")
    st.caption(f"الفترة خارج العينة: {report['oos_period'][0]} → {report['oos_period'][1]} · {report['oos_rows']} ملاحظة")
    st.markdown("**الاستراتيجيات (رهانات أسبوعية، بعد 7 نقاط أساس)**")
    st.dataframe(strategy_table(report), width="stretch", hide_index=True)
    st.markdown("**الطيّات (التحقق التقدّمي مع purge/embargo)**")
    st.dataframe(fold_table(report), width="stretch", hide_index=True)
    with st.expander("البروتوكول والتحفظات"):
        st.json(report.get("protocol", {}))
        for caveat in report.get("caveats", []):
            st.write("• " + caveat)


def render_research_reports(artifacts_root: Path) -> None:
    render_event_section(artifacts_root)
    st.divider()
    render_xgb_section(artifacts_root)
