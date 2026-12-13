"""Streamlit dashboard for the institutional-style gold quant lab."""
from __future__ import annotations

import os
import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from crewai import Crew, Process
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from agents import build_agents
from agent_trace import build_agent_trace
from llm_router import configured_provider_names
from runtime_config import load_runtime_secrets
from tasks import build_tasks


def load_streamlit_secrets() -> None:
    try:
        secrets = st.secrets
    except StreamlitSecretNotFoundError:
        return

    for name, value in secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(name, str(value))


st.set_page_config(
    page_title="Gold X Quant Lab",
    page_icon="📊",
    layout="wide",
)
load_dotenv()
load_runtime_secrets()

st.title("Gold X Quant Lab")
st.caption("Institutional-style, research-only XAU/USD quant workflow")
st.warning(
    "EXPERIMENTAL RESEARCH ONLY — PAPER SIMULATION — NO LIVE EXECUTION. "
    "BUY/SELL/HOLD outputs are not investment advice or live orders."
)

if "agent_trace" not in st.session_state:
    trace_paths = sorted(Path("artifacts").glob("*/agent_trace.json"), reverse=True)
    if trace_paths:
        try:
            st.session_state["agent_trace"] = json.loads(trace_paths[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

missing_data = [
    name for name in ("FRED_API_KEY", "TWELVE_DATA_API_KEY") if not os.getenv(name)
]
providers = configured_provider_names()

left, right = st.columns(2)
with left:
    st.subheader("Resource status")
    if missing_data:
        st.error("Missing data credentials: " + ", ".join(missing_data))
    else:
        st.success("FRED and Twelve Data credentials detected")
with right:
    st.subheader("LLM status")
    if providers:
        st.info(
            "Configured providers (credentials not yet validated): "
            + " → ".join(providers)
        )
    else:
        st.error("No LLM provider with a key and model is configured")

st.divider()
st.subheader("Research gates")
st.write(
    "The CIO can issue GO_FOR_FURTHER_RESEARCH only after audit, trading, risk, "
    "and stress gates pass. Missing real data produces NO-GO."
)

can_run = not missing_data and bool(providers)
if not can_run:
    st.warning(
        "The crew is blocked until the missing resources are added. "
        "No synthetic observations or fabricated results will be used."
    )

if st.button("Run sequential quant crew", type="primary", disabled=not can_run):
    with st.spinner("Running the eight-agent sequential workflow…"):
        try:
            agents = build_agents()
            tasks = build_tasks(agents)
            crew = Crew(
                agents=list(agents.values()),
                tasks=tasks,
                process=Process.sequential,
                verbose=True,
                memory=False,
            )
            result = crew.kickoff()
            raw_outputs = [str(getattr(item, "raw", item)) for item in (getattr(result, "tasks_output", []) or [])]
            st.session_state["agent_trace"] = build_agent_trace(
                raw_outputs,
                datetime.now(timezone.utc).strftime("streamlit-%Y%m%dT%H%M%SZ"),
            )
            st.subheader("Final CIO report")
            st.code(str(result), language="text")
        except Exception as exc:
            st.error("The crew stopped safely before producing a final report.")
            message = str(exc)
            if "401" in message or "invalid_api_key" in message.lower():
                st.error(
                    "The configured LLM API key was rejected (HTTP 401). "
                    "Replace the provider key in Streamlit App settings → Secrets, "
                    "or configure another valid provider and matching MODEL_* value."
                )
            st.exception(exc)

st.divider()
trace_tab, signals_tab, collaboration_tab = st.tabs(["Agent audit trail", "Experimental Signals", "Collaboration plan"])
with trace_tab:
    st.subheader("Agent decisions and handoffs")
    st.caption(
        "This tab shows concise, auditable summaries of outputs and handoffs; "
        "it does not expose private chain-of-thought."
    )
    trace = st.session_state.get("agent_trace")
    if not trace:
        st.info("Run the crew to populate the agent audit trail.")
    else:
        agents_trace = trace.get("agents", [])
        labels = [f"{item.get('stage')}. {item.get('agent')}" for item in agents_trace]
        selected = st.selectbox("Agent", labels) if labels else None
        item = agents_trace[labels.index(selected)] if selected else None
        if item:
            fields = [
                ("ملخص التحليل", item.get("summary")),
                ("الأدلة المستخدمة", item.get("evidence") or "لا توجد أدلة منظمة"),
                ("القرار / الحالة", item.get("decision")),
                ("درجة الحسم", item.get("certainty")),
                ("الأدوات المستخدمة", item.get("tools_used") or "لا توجد أدوات مسجلة"),
                ("نقص البيانات / طلبات الموارد", item.get("data_gaps") or "لا توجد طلبات موارد"),
                ("أسباب الحجب أو المخاطر", item.get("blocking_reasons") or "لا توجد أسباب حجب مسجلة"),
                ("التسليم والخطوة التالية", item.get("next_step")),
            ]
            for title, value in fields:
                st.markdown(f"**{title}**")
                st.write(value)
            st.caption(f"التسليم إلى: {item.get('handoff_to')}")

with signals_tab:
    st.subheader("Experimental Signals")
    st.error(
        "RESEARCH ONLY — PAPER SIMULATION — NO LIVE EXECUTION. "
        "الإشارات المعروضة اقتراحات تجريبية وليست توصيات استثمارية."
    )
    trace = st.session_state.get("agent_trace")
    st.subheader("Agent Thought Process — Auditable Summaries")
    st.caption(
        "يعرض هذا القسم ملخص التفكير القابل للتدقيق والأدلة والقرارات والتسليمات، "
        "ولا يعرض السلسلة الداخلية السرية للنموذج."
    )
    trace_agents = (trace or {}).get("agents", [])
    if not trace_agents:
        st.info("لا يوجد أثر وكلاء محفوظ بعد. شغّل الوكلاء أولًا.")
    else:
        for agent_item in trace_agents:
            label = f"{agent_item.get('stage')}. {agent_item.get('agent')} — {agent_item.get('decision')}"
            with st.expander(label, expanded=False):
                left, right = st.columns(2)
                with left:
                    st.markdown("**ملخص التحليل القابل للتدقيق**")
                    st.write(agent_item.get("summary"))
                    st.markdown("**الأدلة المستخدمة**")
                    st.write(agent_item.get("evidence") or "لا توجد أدلة منظمة")
                    st.markdown("**الأدوات المستخدمة**")
                    st.write(agent_item.get("tools_used") or "لا توجد أدوات مسجلة")
                    st.markdown("**المقاييس**")
                    st.json(agent_item.get("metrics") or {})
                with right:
                    st.markdown("**القرار والحسم**")
                    st.write({"decision": agent_item.get("decision"), "certainty": agent_item.get("certainty")})
                    st.markdown("**نقص البيانات وطلبات الموارد**")
                    st.write(agent_item.get("data_gaps") or "لا توجد طلبات موارد")
                    st.markdown("**المخاطر وأسباب الحجب**")
                    st.write(agent_item.get("blocking_reasons") or "لا توجد أسباب حجب")
                    st.markdown("**التسليم التالي**")
                    st.write({"handoff_to": agent_item.get("handoff_to"), "next_step": agent_item.get("next_step")})
                if agent_item.get("experimental_signal"):
                    st.markdown("**الإشارة البحثية المرتبطة**")
                    st.json(agent_item["experimental_signal"])

    st.divider()
    st.subheader("Structured Experimental Signals")
    signals = [
        {"agent": item.get("agent"), **item["experimental_signal"]}
        for item in trace_agents
        if item.get("experimental_signal")
    ]
    if not signals:
        st.info("لم تُسجل إشارة تجريبية منظمة في آخر تشغيل.")
    else:
        for signal in signals:
            st.markdown(f"### {signal['agent']} — {signal['action']} — {signal['status']}")
            st.caption("paper_only=true | live_execution_allowed=false | confidence is subjective and uncalibrated")
            left, right = st.columns(2)
            with left:
                st.write("**النطاق المتوقع:**", signal.get("expected_range"))
                st.write("**الدخول / الهدف / الوقف:**", signal.get("entry_price"), signal.get("take_profit"), signal.get("stop_loss"))
                st.write("**الأفق وتاريخ المرساة:**", signal.get("horizon"), signal.get("anchor_date"))
            with right:
                st.write("**درجة الاقتناع الذاتية:**", signal.get("agent_confidence"))
                st.write("**ملخص السبب:**", signal.get("rationale_summary"))
                st.write("**شرط الفشل:**", signal.get("failure_condition"))
                st.write("**نقص البيانات:**", signal.get("data_gaps") or "لا يوجد")

with collaboration_tab:
    st.subheader("Structured collaboration contract")
    st.markdown(
        "1. **Economist** يحدد فرضيات قابلة للاختبار وشروط الفشل.  "
        "\n2. **Data Engineer** يثبت المصدر والتاريخ والنقص قبل التحليل.  "
        "\n3. **Quant Researcher** يحول الفرضية إلى تجربة قابلة لإعادة التشغيل.  "
        "\n4. **Code Auditor** يفحص التسريب والتقسيم والمعالجة.  "
        "\n5. **Trader** يختبر التنفيذ الورقي والتكاليف.  "
        "\n6. **Risk Manager** يراجع السحب والمخاطر.  "
        "\n7. **Devil's Advocate** يختبر الأزمات والحالات المضادة.  "
        "\n8. **CIO** يلخص الأدلة، بينما يبقى القرار النهائي حتميًا من ملفات البوابات."
    )
    st.info(
        "إذا طلب وكيل بيانات مفقودة، تنتقل كطلب مورد صريح إلى المرحلة التالية ولا "
        "يُستبدل النقص بتخمين أو بيانات اصطناعية."
    )

st.caption("Research and paper-trading only. This app never places live orders.")
