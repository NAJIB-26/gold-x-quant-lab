"""Run the sequential quant-lab crew and persist structured gate artifacts."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from agents import build_agents
from agent_trace import build_agent_trace
from backtest import run_crisis_backtest_reports
from checkpoint_runner import AGENT_KEYS, GATE_EXPECTATIONS, run_checkpointed_crew
from gate_results import (
    Evidence,
    GateResult,
    blocked_result,
    calculate_cio_decision,
    parse_gate_output,
    save_gate_result,
    save_run_manifest,
    sha256_file,
)
from llm_router import configured_provider_names
from runtime_config import load_runtime_secrets
from scenario_evaluator import evaluate_scenario_file
from storage import QuantLabArchive
from tasks import build_tasks


REQUIRED_DATA_ENV = ("FRED_API_KEY", "TWELVE_DATA_API_KEY")
REQUIRED_GATES = ("DATA_GATE", "AUDIT_GATE", "TRADING_GATE", "RISK_GATE", "STRESS_GATE")
# Derived from the runner's agent order so inserting an agent can never shift the gate lookup.
GATE_TASK_INDEX = {
    gate: AGENT_KEYS.index(agent_key)
    for agent_key, gate in GATE_EXPECTATIONS.items()
    if gate != "CIO_GATE"
}


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _artifact_paths(run_id: str) -> tuple[Path, Path]:
    root = Path("artifacts") / run_id
    return root / "gates", root / "run_manifest.json"


def _write_agent_trace(run_id: str, raw_outputs: list[str]) -> Path:
    path = Path("artifacts") / run_id / "agent_trace.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(build_agent_trace(raw_outputs, run_id), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _save_blocked_run(run_id: str, reason: str, resource: str | None = None) -> int:
    gate_dir, manifest_path = _artifact_paths(run_id)
    gates: dict[str, dict] = {}
    for gate in REQUIRED_GATES:
        result = blocked_result(gate, run_id, reason, resource=resource)
        save_gate_result(result, gate_dir)
        gates[gate] = result.to_dict()
    cio = calculate_cio_decision(gates)
    trace_path = _write_agent_trace(run_id, [])
    save_gate_result(cio, gate_dir)
    paths = {gate: str(gate_dir / f"{gate.lower()}.json") for gate in (*REQUIRED_GATES, "CIO_GATE")}
    save_run_manifest(run_id, paths, cio, manifest_path)
    QuantLabArchive().save_run(run_id, {
        "hypothesis": os.getenv("RESEARCH_HYPOTHESIS", "XAU/USD research run"),
        "decision": cio.status,
        "overall_status": cio.status,
        "summary": reason,
        "blocking_gates": REQUIRED_GATES,
        "manifest_path": str(manifest_path),
        "agent_trace_path": str(trace_path),
    })
    print(f"RESOURCE_REQUEST: {reason}")
    print(f"Artifacts written to {manifest_path}")
    # A blocked research run is an auditable NO_GO, not a malformed run.
    # Keep CI green so the manifest, gates, and resource request are published;
    # structural artifact/test failures remain non-zero in their own steps.
    return 0


def _smoke_test_blocking_reason() -> str | None:
    """Return a fail-closed reason when the pre-Crew LLM smoke test did not pass."""
    smoke_path = Path(os.getenv("LLM_SMOKE_TEST_FILE", "artifacts/llm_smoke_test.json"))
    if not smoke_path.exists():
        return None
    try:
        payload = json.loads(smoke_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"LLM smoke-test artifact is unreadable: {type(exc).__name__}"
    if payload.get("status") != "PASS":
        reason = str(payload.get("reason", "unknown smoke-test failure"))
        return f"LLM smoke test did not pass: {reason}"
    return None


def _write_final_report(
    run_id: str,
    cio: GateResult,
    manifest_path: Path,
    backtest_paths: dict[str, Path],
    scenario_paths: dict[str, Path] | None = None,
) -> Path:
    report_path = Path("artifacts") / f"gold-x-quant-lab-report-{run_id}.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "=== FINAL CIO GATE ===\n"
        + json.dumps(cio.to_dict(), ensure_ascii=False, indent=2)
        + f"\n\nManifest: {manifest_path}\n"
        + "\nCrisis backtest reports:\n"
        + "\n".join(f"- {name}: {path}" for name, path in backtest_paths.items())
        + "\n\nDeterministic scenario evaluation:\n"
        + "\n".join(f"- {name}: {path}" for name, path in (scenario_paths or {}).items())
        + "\n",
        encoding="utf-8",
    )
    return report_path


def _attach_backtest_to_stress_gate(
    result: GateResult, backtest_paths: dict[str, Path]
) -> GateResult:
    """Make the deterministic crisis reports part of the stress-gate evidence."""
    statuses: dict[str, str] = {}
    for crisis in ("2008", "2020"):
        path = backtest_paths[crisis]
        payload = json.loads(path.read_text(encoding="utf-8"))
        statuses[crisis] = str(payload.get("status", "BLOCKED"))
        result.evidence.append(
            Evidence(
                type="file",
                description=f"Deterministic crisis {crisis} backtest report",
                path=str(path),
                value={
                    "status": payload.get("status"),
                    "net_return_pct": payload.get("net_return_pct"),
                    "max_drawdown_pct": payload.get("max_drawdown_pct"),
                    "annualized_volatility_pct": payload.get("annualized_volatility_pct"),
                    "observations": payload.get("observations"),
                    "trades": payload.get("trades"),
                },
                sha256=sha256_file(path),
            )
        )
    result.metrics["deterministic_crisis_backtest_status"] = statuses
    if any(status != "COMPUTED" for status in statuses.values()):
        result.status = "BLOCKED"
        result.blocking_reasons.append(
            "Deterministic crisis backtest did not produce computed reports for both 2008 and 2020."
        )
    return result


def main() -> int:
    load_dotenv()
    load_runtime_secrets()
    run_id = _run_id()
    hypothesis = os.getenv("RESEARCH_HYPOTHESIS", "XAU/USD research run")
    archive = QuantLabArchive()
    memory_context = archive.get_previous_experiences(hypothesis.split(), limit=20)
    missing_data = [name for name in REQUIRED_DATA_ENV if not os.getenv(name)]
    providers = configured_provider_names()
    if missing_data or not providers:
        missing = ", ".join(missing_data) if missing_data else "an LLM provider key and model"
        return _save_blocked_run(run_id, f"Missing required resource(s): {missing}", resource=missing)

    smoke_reason = _smoke_test_blocking_reason()
    if smoke_reason:
        return _save_blocked_run(
            run_id,
            smoke_reason,
            resource="a passing LLM tool-calling smoke test",
        )

    print("LLM provider order: " + " -> ".join(providers))
    gate_dir, manifest_path = _artifact_paths(run_id)
    try:
        agents = build_agents()
        tasks = build_tasks(agents, memory_context=memory_context)
        runner_result = run_checkpointed_crew(
            agents=agents,
            tasks=tasks,
            artifacts_root=Path("artifacts") / "checkpoints",
            input_artifacts_root=Path("artifacts"),
            controls={"entrypoint": "github_actions", "paper_only": True},
            run_id=run_id,
        )
        raw_outputs = runner_result["raw_outputs"]
    except Exception as exc:
        reason = f"Crew execution failed before reliable gate output: {type(exc).__name__}: {exc}"
        return _save_blocked_run(run_id, reason, resource="successful CrewAI execution")

    checkpoint_failure = None
    if runner_result.get("status") == "FAILED":
        checkpoint_failure = (
            f"Checkpoint stopped at {runner_result.get('failed_agent')} "
            f"(stage {runner_result.get('failed_stage')}): "
            f"{runner_result.get('failure_reason', 'unknown failure')}"
        )
        print(f"CHECKPOINT_FAILURE: {checkpoint_failure}")

    agent_trace_path = _write_agent_trace(run_id, raw_outputs)

    backtest_paths = run_crisis_backtest_reports(
        "artifacts/input_data/XAU_USD.csv",
        Path("artifacts") / run_id / "backtest",
    )
    scenario_paths: dict[str, Path] = {}
    scenario_file = os.getenv("SCENARIO_FILE", "").strip()
    price_file = Path("artifacts/input_data/XAU_USD.csv")
    if scenario_file and Path(scenario_file).exists() and price_file.exists():
        scenario_json = Path("artifacts") / run_id / "scenarios" / "evaluation.json"
        scenario_csv = Path("artifacts") / run_id / "scenarios" / "evaluation.csv"
        try:
            evaluate_scenario_file(
                price_file, scenario_file, scenario_json, scenario_csv,
                min_observations=int(os.getenv("SCENARIO_MIN_OBSERVATIONS", "30")),
            )
            scenario_paths = {"json": scenario_json, "csv": scenario_csv}
        except (OSError, ValueError, TypeError) as exc:
            print(f"Scenario evaluation BLOCKED: {type(exc).__name__}: {exc}")

    gates: dict[str, dict] = {}
    for gate, task_index in GATE_TASK_INDEX.items():
        raw = raw_outputs[task_index] if task_index < len(raw_outputs) else None
        if checkpoint_failure and raw is None:
            parsed = blocked_result(
                gate,
                run_id,
                checkpoint_failure,
                resource=f"completed {gate} checkpoint",
            )
        else:
            parsed = parse_gate_output(raw, expected_gate=gate, run_id=run_id)
        if gate == "STRESS_GATE":
            parsed = _attach_backtest_to_stress_gate(parsed, backtest_paths)
        save_gate_result(parsed, gate_dir)
        gates[gate] = parsed.to_dict()

    # CIO is calculated from validated files, not from an LLM's prose or status claim.
    cio = calculate_cio_decision(gates)
    save_gate_result(cio, gate_dir)
    try:
        # Shadow paper run of any experimental signals; labelled with the CIO decision.
        from paper_pipeline import run_paper_pipeline

        run_paper_pipeline(
            json.loads(agent_trace_path.read_text(encoding="utf-8")), price_file,
            Path("artifacts") / run_id / "paper", run_id=run_id, cio_status=cio.status,
        )
    except Exception as exc:  # must never break the research run
        print(f"Paper pipeline skipped: {type(exc).__name__}: {exc}")
    gate_paths = {
        gate: str(gate_dir / f"{gate.lower()}.json")
        for gate in (*REQUIRED_GATES, "CIO_GATE")
    }
    save_run_manifest(run_id, gate_paths, cio, manifest_path)
    report_path = _write_final_report(
        run_id, cio, manifest_path, backtest_paths, scenario_paths=scenario_paths
    )
    archive.save_run(run_id, {
        "hypothesis": hypothesis,
        "decision": cio.status,
        "overall_status": cio.status,
        "summary": cio.summary,
        "blocking_gates": cio.blocking_reasons,
        "memory_context_count": len(memory_context),
        "manifest_path": str(manifest_path),
        "report_path": str(report_path),
        "crisis_backtest_paths": {name: str(path) for name, path in backtest_paths.items()},
        "scenario_evaluation_paths": {name: str(path) for name, path in scenario_paths.items()},
        "agent_trace_path": str(agent_trace_path),
        "checkpoint_status": runner_result.get("status"),
        "failed_agent": runner_result.get("failed_agent"),
        "failure_reason": runner_result.get("failure_reason"),
    })

    print("\n=== FINAL CIO DECISION ===\n")
    print(json.dumps(cio.to_dict(), ensure_ascii=False, indent=2))
    print(f"Run manifest: {manifest_path}")
    print(f"Human-readable report: {report_path}")
    print("Crisis backtest reports:")
    for name, path in backtest_paths.items():
        print(f"  {name}: {path}")
    # A completed run may legitimately produce NO_GO when a research gate
    # rejects the evidence. The manifest/report carry that decision; reserve
    # a non-zero exit code for failures before a reliable run is produced.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
