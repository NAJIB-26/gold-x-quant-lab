"""Institutional-style CrewAI agents for a research-only quant lab."""
from crewai import Agent
from llm_router import build_llm
from tools import (
    audit_python_code,
    check_risk_gate,
    check_trading_costs,
    fetch_fred_series,
    fetch_twelve_data_time_series,
    validate_time_order_and_missingness,
)

COMMON = (
    "Use only supplied or fetched real data. Never invent observations, metrics, credentials, "
    "or performance. If a resource is missing, write RESOURCE_REQUEST with the exact item needed. "
    "This is research and paper-trading only; never place live orders."
)


def build_agents() -> dict[str, Agent]:
    # One shared LLM keeps the OpenRouter model and provider state consistent
    # across all eight agents.
    llm = build_llm()
    economist = Agent(
        role="Economist", goal="Generate testable macroeconomic hypotheses for XAU/USD.",
        backstory=COMMON + " You work on a macro strategy desk connecting rates, inflation, real yields, and the yield curve.",
        llm=llm, allow_delegation=False, verbose=True,
    )
    data_engineer = Agent(
        role="Data Engineer", goal="Acquire, normalize, validate, and document real FRED and Twelve Data inputs.",
        backstory=COMMON + " You own data lineage, timestamps, missingness, revisions, and point-in-time integrity.",
        tools=[fetch_fred_series, fetch_twelve_data_time_series, validate_time_order_and_missingness],
        llm=llm, allow_delegation=False, verbose=True,
    )
    quant = Agent(
        role="Quant Researcher", goal="Build leakage-resistant XGBoost experiments with purged and embargoed time-series validation.",
        backstory=COMMON + " You design reproducible systematic research and expose overlapping labels and calibration limits.",
        llm=llm, allow_delegation=False, verbose=True,
    )
    auditor = Agent(
        role="Code Auditor", goal="Reject code with temporal leakage, random shuffling, unsafe preprocessing, or missing purge/embargo.",
        backstory=COMMON + " You are an independent model-risk code reviewer. Approval requires explicit evidence.",
        tools=[audit_python_code], llm=llm, allow_delegation=False, verbose=True,
    )
    trader = Agent(
        role="Professional Trader", goal="Test whether the proposed strategy can be executed after commission, spread, turnover, and slippage.",
        backstory=COMMON + " You evaluate signals as a real trading desk would, including liquidity, timing, and implementability.",
        tools=[check_trading_costs], llm=llm, allow_delegation=False, verbose=True,
    )
    risk = Agent(
        role="Risk Manager", goal="Measure drawdown and reject models exceeding the declared risk limit.",
        backstory=COMMON + " You own portfolio risk limits, stress assumptions, and model approval conditions.",
        tools=[check_risk_gate], llm=llm, allow_delegation=False, verbose=True,
    )
    devil = Agent(
        role="Devil's Advocate", goal="Break the model using crisis periods and adversarial sensitivity tests.",
        backstory=COMMON + " You search for regime dependence in 2008, 2020, and any period present in supplied data.",
        llm=llm, allow_delegation=False, verbose=True,
    )
    cio = Agent(
        role="Chief Investment Officer", goal="Synthesize reports and approve only when every required gate passes.",
        backstory=COMMON + " You make institutional research decisions. Missing evidence means NO-GO, not an assumed pass.",
        llm=llm, allow_delegation=False, verbose=True,
    )
    return {
        "economist": economist, "data_engineer": data_engineer, "quant": quant,
        "auditor": auditor, "trader": trader, "risk": risk,
        "devil": devil, "cio": cio,
    }
