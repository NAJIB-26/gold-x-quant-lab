"""Sequential institutional workflow with explicit hard gates."""
from crewai import Task


def build_tasks(a: dict):
    t_econ = Task(
        description="""Propose 3-5 falsifiable macro hypotheses for XAU/USD using rates, inflation, real yields, and the yield curve. Define each target, horizon, expected sign, and failure condition. Request missing resources explicitly.""",
        expected_output="A hypothesis register with measurable definitions and RESOURCE_REQUEST entries where needed.",
        agent=a["economist"],
    )
    t_data = Task(
        description="""Using the hypotheses, obtain only real data from FRED and Twelve Data through the available tools. Validate timestamps, revisions, missingness, units, and point-in-time availability. Do not impute silently. If credentials or a symbol are absent, stop with RESOURCE_REQUEST.""",
        expected_output="A data-lineage and quality report, or a precise RESOURCE_REQUEST.",
        agent=a["data_engineer"],
        context=[t_econ],
    )
    t_quant = Task(
        description="""Design and implement a research-only XGBoost experiment. Put preprocessing in a Pipeline. Use sequential non-overlapping test blocks, purge at least the target horizon before each test block, and an explicit embargo after each test block. Report fold-level results, calibration, turnover, and limitations. Do not tune on the final holdout.""",
        expected_output="Reproducible experiment code and results with explicit split indices and no fabricated metrics.",
        agent=a["quant"],
        context=[t_econ, t_data],
    )
    t_audit = Task(
        description="""Audit the quant code and split logic with the audit tool. Reject shuffle=True, unsafe train_test_split, preprocessing outside Pipeline, missing purge, missing embargo, future-feature use, and test-set tuning. Return AUDIT: PASS or AUDIT: FAIL with line-level reasons.""",
        expected_output="AUDIT: PASS or AUDIT: FAIL; failed audits are a hard gate.",
        agent=a["auditor"],
        context=[t_quant],
    )
    t_trader = Task(
        description="""Only if AUDIT: PASS, assess implementability. Require declared commissions, spread/slippage, rebalance timing, liquidity assumptions, turnover, and position sizing. Run the trading-cost gate. Return TRADING_GATE: PASS or TRADING_GATE: FAIL. If audit failed, return TRADING_GATE: BLOCKED.""",
        expected_output="TRADING_GATE: PASS, FAIL, or BLOCKED with cost-adjusted evidence.",
        agent=a["trader"],
        context=[t_audit, t_quant],
    )
    t_risk = Task(
        description="""Only if TRADING_GATE: PASS, calculate maximum drawdown and stress losses from actual results. Apply a 15% maximum drawdown limit unless the user supplied another limit. Return RISK_GATE: PASS or RISK_GATE: FAIL. If trading failed, return RISK_GATE: BLOCKED.""",
        expected_output="RISK_GATE: PASS, FAIL, or BLOCKED with drawdown evidence.",
        agent=a["risk"],
        context=[t_trader, t_quant],
    )
    t_devil = Task(
        description="""Only if RISK_GATE: PASS, attack the model across 2008 and 2020 when those periods exist in the supplied data, plus alternate block offsets, costs, and regimes. Do not manufacture crisis results when data are absent; issue RESOURCE_REQUEST. Return STRESS_GATE: PASS or STRESS_GATE: FAIL.""",
        expected_output="STRESS_GATE: PASS or STRESS_GATE: FAIL with crisis and sensitivity evidence.",
        agent=a["devil"],
        context=[t_risk, t_quant, t_data],
    )
    t_cio = Task(
        description="""Act as CIO. Approve only if AUDIT: PASS, TRADING_GATE: PASS, RISK_GATE: PASS, and STRESS_GATE: PASS, with no unresolved RESOURCE_REQUEST. Otherwise issue NO-GO and list the blocking evidence. Never approve production deployment or live trading from this research workflow.""",
        expected_output="Final decision: GO_FOR_FURTHER_RESEARCH or NO-GO, with gate evidence and resource requests.",
        agent=a["cio"],
        context=[t_audit, t_trader, t_risk, t_devil],
    )
    return [t_econ, t_data, t_quant, t_audit, t_trader, t_risk, t_devil, t_cio]
