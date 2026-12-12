"""Streamlit dashboard for the institutional-style gold quant lab."""
from __future__ import annotations

import os

import streamlit as st
from crewai import Crew, Process
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from agents import build_agents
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

st.caption("Research and paper-trading only. This app never places live orders.")
