"""Sequential institutional workflow with explicit JSON hard gates."""
from datetime import date

from crewai import Task


JSON_RULES = """
Return exactly one JSON object matching the gate schema. Do not use Markdown fences
or prose outside JSON. Include schema_version='1.0', gate, status, generated_at_utc,
run_id, summary, metrics, thresholds, evidence, blocking_reasons, and resource_requests.
A PASS requires measurable evidence. FAIL, BLOCKED, and NO_GO require blocking_reasons.
Never invent observations, metrics, credentials, or performance.
The summary is an auditable handoff for the next agent: state what was tested,
what the evidence supports, what remains uncertain, and the exact next action.
Evidence descriptions must identify the dataset, tool result, file, or metric;
resource_requests must name the missing item, why it is needed, and which downstream
stage is blocked. Do not expose private chain-of-thought; provide concise conclusions
and evidence-backed reasons only.
"""

SIGNAL_CONTRACT = """
If you form a trading view, include exactly one complete optional
metrics.experimental_signal object with this contract:
{"action":"BUY|SELL|HOLD|REDUCE|NO_ACTION","horizon":"...",
"anchor_date":"YYYY-MM-DD","anchor_price":0.0,
"expected_range":{"low":0.0,"high":0.0},"entry_price":0.0,
"take_profit":0.0,"stop_loss":0.0,"agent_confidence":0.0,
"confidence_type":"subjective_uncalibrated",
"rationale_summary":"short evidence-based reason",
"failure_condition":"specific falsification condition","evidence":[],
"data_gaps":[],"status":"PROPOSED","paper_only":true,
"live_execution_allowed":false}
Do not use zero, 'unspecified', or invented values for missing required fields.
If a complete view cannot be supported, omit experimental_signal and explain the
missing resources in the parent gate object. NO_ACTION without a complete price
anchor and range is a decision note, not a paper-tradable signal.
"""


def build_tasks(a: dict, memory_context: list[dict] | None = None):
    memory_context = memory_context or []
    memory_text = (
        "No matching archived research runs were found."
        if not memory_context else str(memory_context)
    )
    # The stress gate explicitly tests the 2008 crisis when that period is
    # available, so the shared fetch window must include it.
    start_date = "2008-01-01"
    end_date = date.today().isoformat()
    t_econ = Task(
        description=f"""Propose 3-5 falsifiable macroeconomic hypotheses for XAU/USD using rates,
inflation, real yields, and the yield curve. Define each target, horizon, expected sign,
and failure condition. Request missing resources explicitly.

Historical archive context is research memory only; do not treat it as validated
performance, a forecast, or a gate result. Do not repeat a failed hypothesis unless
the changed variables and the reason for retesting are explicit.
Archived context:
{memory_text}""",
        expected_output="A hypothesis register for downstream research; no gate JSON is required for this task.",
        agent=a["economist"],
    )
    t_data = Task(
        description=f"""Load the required datasets from the private, verified historical archive.
Do not call FRED or Twelve Data from an agent run and do not attempt a full-history API
download. The archive updater runs separately after market close.

Call fetch_fred_series for each exact series ID: DFII10, DGS10, DGS2, and T10YIE;
call fetch_twelve_data_time_series with symbol=\"XAU/USD\", interval=\"1day\".
The archive must cover the research window beginning {start_date}; the reference run date is
{end_date}. Each tool verifies the remote CSV against its manifest SHA-256, materializes the
CSV as an input artifact, and returns a compact provenance manifest.
Then call validate_time_order_and_missingness with the exact dataset_id returned by each
loader (date_column=\"date\" for FRED and \"datetime\" for Twelve Data). It must use the
archive's previously recorded validation and integrity evidence; do not revalidate historical
values on every run. Never pass raw CSV rows back to the model or validation tool.

{JSON_RULES}
Set gate=\"DATA_GATE\". Report every dataset, row count, date range, source, last observation,
archived validation status, and tool evidence. Mark a dataset acquired only if its archive
loader returned data and its manifest/checksum passed. If archive access, provenance,
freshness, or integrity fails, add an exact resource_requests item and use BLOCKED or FAIL.
""",
        expected_output="One valid DATA_GATE JSON object.",
        agent=a["data_engineer"],
        context=[t_econ],
    )
    t_quant = Task(
        description=f"""Design and implement a research-only XGBoost experiment. Put preprocessing in a
Pipeline. Use sequential non-overlapping test blocks, purge at least the target horizon
before each test block, and an explicit embargo after each test block. Report fold-level
results, calibration, turnover, and limitations. Report executable performance metrics
separately for the 2008 and 2020 crisis periods when those periods exist in the supplied
data, including the period date range, observations, return or loss, and drawdown. The
orchestrator also runs the deterministic xau_usd_20d_momentum_reference backtest from
backtest.py and stores crisis_2008.json and crisis_2020.json; never replace those files
with prose or fabricate XGBoost metrics. Do not treat a date range alone as a performance
metric. Do not tune on the final holdout. Do not claim execution or metrics without
executable evidence.

{SIGNAL_CONTRACT}
This is a paper signal only and must never be presented as a final or live decision.""",
        expected_output="Reproducible experiment code and results with explicit split indices and no fabricated metrics.",
        agent=a["quant"],
        context=[t_econ, t_data],
    )
    t_audit = Task(
        description=f"""Audit the quant code and split logic with the audit tool. Reject shuffle=True,
unsafe train_test_split, preprocessing outside Pipeline, missing purge, missing embargo,
future-feature use, and test-set tuning.

{JSON_RULES}
Set gate=\"AUDIT_GATE\". Include one metric per rule and code-reference evidence.
""",
        expected_output="One valid AUDIT_GATE JSON object.",
        agent=a["auditor"],
        context=[t_quant],
    )
    t_trader = Task(
        description=f"""Only if AUDIT_GATE is PASS, assess implementability. Require declared commissions,
spread/slippage, rebalance timing, liquidity assumptions, turnover, and position sizing.
Use the conservative research assumptions commission_bps=5.0 and slippage_bps=2.0
unless supplied evidence supports higher costs. Call check_trading_costs with those
numeric values, state the result, and document a liquid XAU/USD assumption. If audit
failed or evidence is missing, return BLOCKED.

{JSON_RULES}
Set gate="TRADING_GATE" and include cost-tool evidence and thresholds.
{SIGNAL_CONTRACT}
Never call it a final decision or live order.
""",
        expected_output="One valid TRADING_GATE JSON object.",
        agent=a["trader"],
        context=[t_audit, t_quant],
    )
    t_risk = Task(
        description=f"""Only if TRADING_GATE is PASS, calculate maximum drawdown and stress losses from
actual results. Apply a 15% maximum drawdown limit unless another limit is supplied.
If trading failed, return BLOCKED.

{JSON_RULES}
Set gate=\"RISK_GATE\" and include drawdown metrics, limit thresholds, and evidence.
""",
        expected_output="One valid RISK_GATE JSON object.",
        agent=a["risk"],
        context=[t_trader, t_quant],
    )
    t_devil = Task(
        description=f"""Only if RISK_GATE is PASS, attack the model across 2008 and 2020 when those
periods exist in supplied data, plus alternate block offsets, costs, and regimes. Review
the deterministic crisis reports produced by backtest.py when present, including their
status, SHA-backed file evidence, costs, and baseline comparison. Do not manufacture
crisis results when data are absent; issue a resource request.

{JSON_RULES}
Set gate=\"STRESS_GATE\" and include tested-period and sensitivity evidence.
""",
        expected_output="One valid STRESS_GATE JSON object.",
        agent=a["devil"],
        context=[t_risk, t_quant, t_data],
    )
    t_cio = Task(
        description=f"""Review the structured gate files under artifacts/gates rather than relying on
prose. The deterministic orchestrator will compute the final decision from those files.
Summarize the evidence only and never override a failed or blocked gate.

{JSON_RULES}
Set gate=\"CIO_GATE\". Use status=\"NO_GO\" if any required gate is not PASS;
otherwise use GO_FOR_FURTHER_RESEARCH. This workflow never approves production deployment
or live trading.""",
        expected_output="One valid CIO_GATE JSON object; the orchestrator remains authoritative.",
        agent=a["cio"],
        context=[t_data, t_audit, t_trader, t_risk, t_devil],
    )
    return [t_econ, t_data, t_quant, t_audit, t_trader, t_risk, t_devil, t_cio]
