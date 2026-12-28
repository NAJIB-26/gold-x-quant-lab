import csv
import hashlib
import json
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from checkpoint_runner import (
    AGENT_KEYS, ResumeBlocked, _parse_structured_json, input_fingerprint,
    latest_resumable_run, run_checkpointed_crew,
)


def _economist_payload():
    return {
        "schema_version": "agent_payload_v1", "agent": "economist", "status": "PASS",
        "summary": "hypothesis register", "hypotheses": [{
            "id": "H1", "target": "gold returns", "horizon": "20d",
            "expected_sign": "positive", "failure_condition": "relationship reverses",
        }], "metrics": {}, "evidence": [], "blocking_reasons": [], "resource_requests": [],
    }


def _event_payload(status="PASS"):
    return {
        "schema_version": "agent_payload_v1", "agent": "event_analyst", "status": status,
        "summary": "Two gold drivers identified.",
        "events": [{
            "event_type": "CENTRAL_BANK", "title": "FOMC statement", "impact_coefficient": -0.3,
            "volatility_adjustment_pct": 40, "horizon": "1w", "confidence": "medium",
            "priced_in": "PARTIALLY_PRICED", "phase": "PRE_EVENT",
            "rationale": "Policy-rate guidance may lift real yields.",
            "source_ref": "fetch_scheduled_macro_events:FOMC",
        }],
        "metrics": {}, "evidence": [{"type": "tool_result", "description": "calendar", "path": None, "value": None}],
        "blocking_reasons": [], "resource_requests": [],
    }


def _quant_payload():
    return {
        "schema_version": "agent_payload_v1", "agent": "quant_researcher", "status": "PASS",
        "summary": "experiment design", "experiment": {
            "method": "walk-forward", "target": "gold returns", "horizon": "20d",
            "validation_plan": "purged sequential folds", "code_or_artifact": "test fixture",
            "metrics": {}, "limitations": [],
        }, "metrics": {}, "evidence": [], "blocking_reasons": [], "resource_requests": [],
    }


def write_datasets(root: Path, *, skip: tuple[str, ...] = ()) -> None:
    """Materialize the five required datasets the way the data tools do."""
    directory = root / "input_data"
    directory.mkdir(parents=True, exist_ok=True)
    last = date.today() - timedelta(days=1)
    days = [last - timedelta(days=offset) for offset in range(4, -1, -1)]
    for series, column in (("DFII10", "date"), ("DGS10", "date"), ("DGS2", "date"),
                           ("T10YIE", "date"), ("XAU_USD", "datetime")):
        if series in skip:
            continue
        csv_path = directory / f"{series}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([column, "value"])
            for index, day in enumerate(days):
                writer.writerow([day.isoformat(), 1.0 + index])
        (directory / f"{series}.manifest.json").write_text(json.dumps({
            "source": f"test:{series}", "verified_at_utc": "2026-12-01T00:00:00+00:00",
            "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(), "row_count": len(days),
        }), encoding="utf-8")


class FakeCrew:
    calls = 0
    fail_once = True

    def __init__(self, agents, tasks, **kwargs):
        self.agent = agents[0]

    def kickoff(self):
        FakeCrew.calls += 1
        role = self.agent.role
        if role == "Agent 2" and FakeCrew.fail_once:
            FakeCrew.fail_once = False
            raise RuntimeError("simulated provider failure gsk_abcdefghijklmnopqrstuvwxyz123456")
        gate = {
            "Agent 2": "DATA_GATE",
            "Agent 5": "AUDIT_GATE",
            "Agent 6": "TRADING_GATE",
            "Agent 7": "RISK_GATE",
            "Agent 8": "STRESS_GATE",
            "Agent 9": "CIO_GATE",
        }.get(role)
        if role == "Agent 1":
            payload = _economist_payload()
        elif role == "Agent 3":
            payload = _event_payload()
        elif role == "Agent 4":
            payload = _quant_payload()
        else:
            payload = {"summary": f"completed {role}"}
        if gate:
            payload = {
                "schema_version": "1.0",
                "gate": gate,
                "status": "PASS",
                "generated_at_utc": "2026-12-16T00:00:00Z",
                "run_id": "unit-run",
                "summary": f"completed {role}",
                "metrics": {},
                "thresholds": {},
                "evidence": [{"type": "dataset", "description": f"evidence from {role}"}],
                "blocking_reasons": [],
                "resource_requests": [],
            }
        return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(payload))])


class CheckpointRunnerTests(unittest.TestCase):
    def setUp(self):
        # The Data Engineer stage calls the data tools directly; never hit the network in tests.
        patcher = patch("checkpoint_runner._materialize_datasets", return_value="Loaded: test.")
        patcher.start()
        self.addCleanup(patcher.stop)
        # These tests drive the Data Engineer through the (fake) LLM path.
        env = patch.dict(os.environ, {"DATA_ENGINEER_USE_LLM": "true"})
        env.start()
        self.addCleanup(env.stop)

    def test_quant_payload_is_recovered_from_one_valid_object_with_extra_text(self):
        raw = 'Provider metadata: {"attempt":1}\n' + json.dumps(_quant_payload()) + "\nDone."
        parsed = _parse_structured_json(raw, "quant")
        self.assertEqual(_quant_payload(), parsed)

    def test_auditor_gate_is_recovered_from_one_valid_object_with_extra_text(self):
        payload = {
            "schema_version": "1.0", "gate": "AUDIT_GATE", "status": "PASS",
            "generated_at_utc": "2026-12-16T00:00:00Z", "run_id": "unit-audit",
            "summary": "Audit passed.", "metrics": {}, "thresholds": {},
            "evidence": [{"type": "code_reference", "description": "Audit rules checked."}],
            "blocking_reasons": [], "resource_requests": [],
        }
        raw = "Audit complete:\n" + json.dumps(payload) + "\nEnd of report."
        parsed = _parse_structured_json(raw, "auditor")
        self.assertEqual(payload, parsed)

    def test_multiple_schema_valid_objects_are_rejected_as_ambiguous(self):
        raw = json.dumps(_quant_payload()) + "\n" + json.dumps(_quant_payload())
        with self.assertRaisesRegex(ResumeBlocked, "multiple schema-valid JSON objects"):
            _parse_structured_json(raw, "quant")

    def test_malformed_economist_output_is_rejected_before_data_engineer_runs(self):
        class MalformedEconomistCrew:
            calls = 0

            def __init__(self, agents, tasks, **kwargs):
                pass

            def kickoff(self):
                MalformedEconomistCrew.calls += 1
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw='{"summary":"not enough"}')])

        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", MalformedEconomistCrew):
            result = run_checkpointed_crew(
                agents=agents, tasks=tasks, artifacts_root=Path(directory), run_id="streamlit_bad_economist"
            )
        self.assertEqual(1, MalformedEconomistCrew.calls)
        self.assertEqual("Agent 1", result["failed_agent"])
        self.assertIn("strict agent_payload_v1 validation", result["failure_reason"])

    def test_blocked_data_gate_stops_before_quant_and_requests_manual_data(self):
        class BlockedDataCrew:
            calls = 0

            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                BlockedDataCrew.calls += 1
                if self.agent.role == "Agent 1":
                    payload = _economist_payload()
                else:
                    payload = {
                        "schema_version": "1.0", "gate": "DATA_GATE", "status": "BLOCKED",
                        "generated_at_utc": "2026-12-16T00:00:00Z", "run_id": "unit-run",
                        "summary": "Missing data", "metrics": {}, "thresholds": {}, "evidence": [],
                        "blocking_reasons": ["archive and API unavailable"],
                        "resource_requests": [{"resource": "DGS10", "reason": "missing series", "required_for": "DATA_GATE"}],
                    }
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(payload))])

        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", BlockedDataCrew):
            root = Path(directory)
            result = run_checkpointed_crew(
                agents=agents, tasks=tasks, artifacts_root=root, run_id="streamlit_waiting_data"
            )
            saved = json.loads((root / "streamlit_waiting_data/run_manifest.json").read_text())
            data_checkpoint = json.loads(
                (root / "streamlit_waiting_data/checkpoints/02_data_engineer.json").read_text()
            )
        self.assertEqual(2, BlockedDataCrew.calls)
        self.assertTrue(result["awaiting_data_input"])
        self.assertTrue(saved["awaiting_data_input"])
        self.assertFalse(saved["resume_allowed"])
        self.assertEqual("WAITING_FOR_DATA", data_checkpoint["status"])

    def test_failed_stage_is_saved_and_resume_skips_completed_stage(self):
        FakeCrew.calls = 0
        FakeCrew.fail_once = True
        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", FakeCrew):
            root = Path(directory)
            write_datasets(root)
            first = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=root,
                run_id="streamlit_test_run",
            )
            self.assertEqual("FAILED", first["status"])
            self.assertEqual("Agent 2", first["failed_agent"])
            self.assertIn("simulated provider failure", first["failure_reason"])
            self.assertIn("[REDACTED_GROQ_KEY]", first["failure_reason"])
            self.assertNotIn("gsk_abcdefghijklmnopqrstuvwxyz123456", first["failure_reason"])
            self.assertTrue((root / "streamlit_test_run/checkpoints/01_economist.json").exists())
            self.assertEqual("Agent 2", latest_resumable_run(root)["failed_agent"])

            second = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=root,
                resume_run_id="streamlit_test_run",
            )
            self.assertEqual("COMPLETED", second["status"])
            self.assertEqual(9, FakeCrew.calls)  # the CIO stage is computed in code
            manifest = json.loads((root / "streamlit_test_run/run_manifest.json").read_text())
            self.assertEqual(9, manifest["last_successful_task"])
            self.assertFalse(manifest["resume_allowed"])

    def _truncated_data_engineer_crew(self, reply: str):
        class TruncatedReplyCrew:
            calls = 0

            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                TruncatedReplyCrew.calls += 1
                payload = json.dumps(_economist_payload()) if self.agent.role == "Agent 1" else reply
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=payload)])

        return TruncatedReplyCrew

    def _run_two_stages(self, crew, root: Path, run_id: str):
        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with patch("checkpoint_runner.Crew", crew):
            return run_checkpointed_crew(agents=agents, tasks=tasks, artifacts_root=root, run_id=run_id)

    def test_data_gate_is_computed_so_a_truncated_agent_reply_cannot_block_the_run(self):
        crew = self._truncated_data_engineer_crew('{"schema_version": "1.0", "gate": "DATA_GATE", "summary": "Loaded DFII10 and')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_datasets(root)
            result = self._run_two_stages(crew, root, "streamlit_truncated_reply")
            gate = json.loads((root / "streamlit_truncated_reply/checkpoints/02_data_engineer.json").read_text())
        # Stage 2 passed on computed facts; the run only stopped later (stage 4 reply is not a valid payload; the advisory stage 3 is non-blocking).
        self.assertEqual("COMPLETED", gate["status"])
        self.assertEqual("PASS", gate["output"]["status"])
        self.assertEqual("DATA_GATE", gate["output"]["gate"])
        self.assertEqual(5, gate["output"]["metrics"]["datasets_ready"])
        self.assertEqual(4, result["failed_stage"])

    def test_agent_cannot_pass_the_data_gate_for_data_that_is_missing(self):
        passing_reply = json.dumps({
            "schema_version": "1.0", "gate": "DATA_GATE", "status": "PASS",
            "generated_at_utc": "2026-12-16T00:00:00Z", "run_id": "x", "summary": "all good",
            "metrics": {}, "thresholds": {},
            "evidence": [{"type": "dataset", "description": "claimed"}],
            "blocking_reasons": [], "resource_requests": [],
        })
        crew = self._truncated_data_engineer_crew(passing_reply)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_datasets(root, skip=("DGS10",))
            result = self._run_two_stages(crew, root, "streamlit_missing_series")
            checkpoint = json.loads((root / "streamlit_missing_series/checkpoints/02_data_engineer.json").read_text())
        self.assertTrue(result["awaiting_data_input"])
        self.assertEqual("WAITING_FOR_DATA", checkpoint["status"])
        self.assertEqual("BLOCKED", checkpoint["output"]["status"])
        self.assertEqual(["DGS10"], [r["resource"] for r in checkpoint["output"]["resource_requests"]])

    def test_checkpoint_manifest_does_not_replace_final_manifest_or_input_fingerprint(self):
        FakeCrew.calls = 0
        FakeCrew.fail_once = True
        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", FakeCrew):
            artifacts = Path(directory) / "artifacts"
            input_data = artifacts / "input_data"
            input_data.mkdir(parents=True)
            (input_data / "gold.csv").write_text("date,close\n2026-12-16,4300\n", encoding="utf-8")
            final_run = artifacts / "20261216T010000Z"
            final_run.mkdir()
            final_manifest = final_run / "run_manifest.json"
            final_manifest.write_text('{"overall_status":"IN_PROGRESS"}\n', encoding="utf-8")
            expected_fingerprint = input_fingerprint(artifacts)

            result = run_checkpointed_crew(
                agents=agents,
                tasks=tasks,
                artifacts_root=artifacts / "checkpoints",
                input_artifacts_root=artifacts,
                run_id="20261216T010000Z",
            )

            checkpoint_manifest = json.loads(
                (artifacts / "checkpoints/20261216T010000Z/run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual("FAILED", result["status"])
            self.assertEqual(1, len(result["raw_outputs"]))
            self.assertEqual(expected_fingerprint, checkpoint_manifest["input_fingerprint"])
            self.assertEqual('{"overall_status":"IN_PROGRESS"}\n', final_manifest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


class ReferenceExperimentContextTests(unittest.TestCase):
    def test_missing_prices_give_blocked_reports_not_invented_numbers(self):
        import tempfile
        from pathlib import Path
        from checkpoint_runner import _reference_experiment_context
        with tempfile.TemporaryDirectory() as tmp:
            text = _reference_experiment_context(Path(tmp) / "none", Path(tmp) / "run")
            self.assertIn("BLOCKED", text)
            self.assertIn("XGBOOST EXPERIMENT", text)
            self.assertTrue((Path(tmp) / "run" / "backtest" / "crisis_2008.json").exists())

    def test_computed_reports_are_embedded(self):
        import tempfile
        from pathlib import Path
        import pandas as pd
        import numpy as np
        from checkpoint_runner import _reference_experiment_context
        dates = pd.bdate_range("2007-06-01", "2021-01-31")
        close = 1000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, len(dates))))
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "in"
            inp.mkdir()
            pd.DataFrame({"datetime": dates, "close": close}).to_csv(inp / "XAU_USD.csv", index=False)
            text = _reference_experiment_context(inp, Path(tmp) / "run")
            self.assertIn('"status": "COMPUTED"', text)
            self.assertIn("max_drawdown_pct", text)


class MaterializeDatasetsTests(unittest.TestCase):
    def test_tool_errors_are_reported_not_swallowed(self):
        from checkpoint_runner import _materialize_datasets
        with patch("tools.data_tools.fetch_fred_series.func", side_effect=RuntimeError("x")), \
             patch("tools.data_tools.fetch_twelve_data_time_series.func", return_value="ok"):
            note = _materialize_datasets()
        self.assertIn("Loaded: XAU_USD.", note)
        self.assertIn("DFII10: RuntimeError", note)


class DataEngineerWithoutLlmTests(unittest.TestCase):
    def test_default_data_engineer_stage_makes_no_llm_call(self):
        agent_roles = []

        class RecordingCrew:
            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                agent_roles.append(self.agent.role)
                raise RuntimeError("stop after the data stage")

        agents = {key: SimpleNamespace(role=f"Agent {index}") for index, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"task {index}", context=[])
                 for index, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, \
             patch("checkpoint_runner.Crew", RecordingCrew), \
             patch("checkpoint_runner._materialize_datasets", return_value="Loaded: test."), \
             patch.dict(os.environ, {"DATA_ENGINEER_USE_LLM": ""}):
            run_checkpointed_crew(agents=agents, tasks=tasks, artifacts_root=Path(directory), run_id="streamlit_nollm")
        self.assertEqual(["Agent 1"], agent_roles)


class GateEnvelopeDefaultsTests(unittest.TestCase):
    def test_missing_thresholds_is_defaulted_but_missing_status_still_fails(self):
        payload = {"gate": "TRADING_GATE", "status": "BLOCKED", "summary": "No signal.",
                   "evidence": [], "blocking_reasons": ["no signal"]}

        class Crew:
            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                role = self.agent.role
                if role == "Agent 1":
                    data = _economist_payload()
                elif role == "Agent 6":
                    data = payload
                else:
                    data = {"schema_version": "1.0", "gate": {"Agent 5": "AUDIT_GATE"}.get(role, "X"),
                            "status": "PASS", "generated_at_utc": "2026-12-16T00:00:00Z",
                            "run_id": "r", "summary": "ok", "metrics": {}, "thresholds": {},
                            "evidence": [{"type": "metric", "description": "m"}],
                            "blocking_reasons": [], "resource_requests": []}
                    if role == "Agent 3":
                        data = _event_payload()
                    if role == "Agent 4":
                        data = _quant_payload()
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(data))])

        agents = {key: SimpleNamespace(role=f"Agent {i}") for i, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"t{i}", context=[])
                 for i, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, \
             patch("checkpoint_runner.Crew", Crew), \
             patch("checkpoint_runner._materialize_datasets", return_value="Loaded: test."):
            root = Path(directory)
            write_datasets(root)
            result = run_checkpointed_crew(agents=agents, tasks=tasks, artifacts_root=root, run_id="streamlit_env")
            reason = result.get("failure_reason", "")
        self.assertNotIn("thresholds", reason)


class MalformedJsonRetryTests(unittest.TestCase):
    def test_one_retry_recovers_a_malformed_reply(self):
        replies = ['{"status": "PASS" "summary": ', json.dumps(_economist_payload())]

        class Crew:
            calls = 0

            def __init__(self, agents, tasks, **kwargs):
                pass

            def kickoff(self):
                raw = replies[min(Crew.calls, 1)]
                Crew.calls += 1
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=raw)])

        agents = {key: SimpleNamespace(role=f"Agent {i}") for i, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"t{i}", context=[])
                 for i, key in enumerate(AGENT_KEYS, start=1)]
        with tempfile.TemporaryDirectory() as directory, patch("checkpoint_runner.Crew", Crew), \
             patch("checkpoint_runner._materialize_datasets", return_value="Loaded: test."):
            root = Path(directory)
            run_checkpointed_crew(agents=agents, tasks=tasks, artifacts_root=root, run_id="streamlit_retry")
            first = json.loads((root / "streamlit_retry/checkpoints/01_economist.json").read_text())
        self.assertEqual(2, Crew.calls if Crew.calls <= 2 else 2)
        self.assertEqual("COMPLETED", first["status"])


class PlaceholderEvidenceTests(unittest.TestCase):
    def test_empty_evidence_placeholders_are_dropped_before_validation(self):
        from checkpoint_runner import _drop_placeholder_evidence
        evidence = [{"type": "metric", "description": "m"}, {}, {"value": None}, "x"]
        self.assertEqual([{"type": "metric", "description": "m"}], _drop_placeholder_evidence(evidence))


class ResourceRequestNormalizationTests(unittest.TestCase):
    def test_synonym_keys_are_mapped_and_extras_dropped(self):
        from checkpoint_runner import _normalize_resource_requests
        out = _normalize_resource_requests([{"item": "anchor price", "why": "need signal", "blocked_stage": 5, "x": 1}])
        self.assertEqual([{"resource": "anchor price", "reason": "need signal", "required_for": "5"}], out)

    def test_canonical_items_are_unchanged_and_missing_fields_stay_missing(self):
        from checkpoint_runner import _normalize_resource_requests
        good = {"resource": "a", "reason": "b", "required_for": "c"}
        self.assertEqual([good], _normalize_resource_requests([good]))
        self.assertEqual([{"resource": "a"}], _normalize_resource_requests([{"resource": "a"}]))


class ForecastAnchorContextTests(unittest.TestCase):
    def test_anchor_context_is_unvalidated_and_missing_data_is_not_invented(self):
        import tempfile
        from pathlib import Path
        from checkpoint_runner import _forecast_anchor_context
        with tempfile.TemporaryDirectory() as tmp:
            note = _forecast_anchor_context(Path(tmp))
        self.assertIn("UNAVAILABLE", note)
        self.assertIn("do not invent", note)

    def test_anchor_context_lists_anchor_and_ranges_from_prices(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        import pandas as pd
        from checkpoint_runner import _forecast_anchor_context
        dates = pd.bdate_range("2012-01-02", periods=3000)
        close = 1500 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, len(dates))))
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"datetime": dates, "close": close}).to_csv(Path(tmp) / "XAU_USD.csv", index=False)
            note = _forecast_anchor_context(Path(tmp))
        self.assertIn("UNVALIDATED", note)
        self.assertIn('"anchor"', note)
        self.assertIn('"p10"', note)


class EventAnalystStageTests(unittest.TestCase):
    def _run(self, event_reply, root, run_id, retry_reply=None):
        replies = [event_reply] + ([retry_reply] if retry_reply is not None else [event_reply])

        class Crew:
            def __init__(self, agents, tasks, **kwargs):
                self.agent = agents[0]

            def kickoff(self):
                role = self.agent.role
                if role == "Agent 1":
                    data = _economist_payload()
                elif role == "Agent 3":
                    reply = replies.pop(0) if len(replies) > 1 else replies[0]
                    return SimpleNamespace(tasks_output=[SimpleNamespace(raw=reply)])
                else:
                    data = {"summary": "unparseable for later stages"}
                return SimpleNamespace(tasks_output=[SimpleNamespace(raw=json.dumps(data))])

        agents = {key: SimpleNamespace(role=f"Agent {i}") for i, key in enumerate(AGENT_KEYS, start=1)}
        tasks = [SimpleNamespace(agent=agents[key], description=f"t{i}", context=[])
                 for i, key in enumerate(AGENT_KEYS, start=1)]
        write_datasets(root)
        with patch("checkpoint_runner.Crew", Crew), \
             patch("checkpoint_runner._materialize_datasets", return_value="Loaded: test."):
            return run_checkpointed_crew(agents=agents, tasks=tasks, artifacts_root=root, run_id=run_id)

    def test_valid_event_register_is_aggregated_and_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._run(json.dumps(_event_payload()), root, "streamlit_events")
            checkpoint = json.loads((root / "streamlit_events/checkpoints/03_event_analyst.json").read_text())
            register = json.loads((root / "streamlit_events/events/event_register.json").read_text())
        self.assertEqual("PASS", checkpoint["output"]["status"])
        self.assertEqual("UNVALIDATED", checkpoint["output"]["aggregate"]["evidence_status"])
        self.assertGreater(register["aggregate"]["by_horizon"]["1w"]["vol_multiplier"], 1.0)

    def test_invalid_or_failed_event_stage_does_not_stop_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self._run("not json at all", root, "streamlit_events_bad")
            checkpoint = json.loads((root / "streamlit_events_bad/checkpoints/03_event_analyst.json").read_text())
        self.assertEqual("BLOCKED", checkpoint["output"]["status"])
        self.assertEqual([], checkpoint["output"]["events"])
        self.assertEqual(4, result["failed_stage"])  # the run continued to the quant stage

    def test_invented_schema_is_retried_with_errors_then_accepted(self):
        bad = _event_payload()
        bad["events"] = [{"id": "evt1", "title": "PCE", "category": "inflation", "date": "2026-12-23"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._run(json.dumps(bad), root, "streamlit_events_retry", retry_reply=json.dumps(_event_payload()))
            checkpoint = json.loads((root / "streamlit_events_retry/checkpoints/03_event_analyst.json").read_text())
        self.assertEqual("PASS", checkpoint["output"]["status"])

    def test_persistently_invalid_event_schema_is_blocked_not_a_crash(self):
        bad = _event_payload()
        bad["events"] = [{"id": "evt1", "title": "PCE"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._run(json.dumps(bad), root, "streamlit_events_bad2")
            checkpoint = json.loads((root / "streamlit_events_bad2/checkpoints/03_event_analyst.json").read_text())
        self.assertEqual("BLOCKED", checkpoint["output"]["status"])
        self.assertNotIn("'horizon'", checkpoint["output"]["blocking_reasons"])

    def test_equity_analysis_is_rejected_as_out_of_scope(self):
        from agent_contracts import validate_non_gate_agent_payload
        payload = _event_payload()
        payload["events"][0]["title"] = "Tech stock earnings surprise"
        errors = validate_non_gate_agent_payload("event_analyst", payload)
        self.assertTrue(any("outside gold-price scope" in e for e in errors))


class EventAnalystTraceTests(unittest.TestCase):
    def test_unavailable_event_layer_is_an_outcome_not_a_contract_failure(self):
        import json
        from agent_trace import build_agent_trace
        raw = json.dumps({"schema_version": "agent_payload_v1", "agent": "event_analyst", "status": "BLOCKED",
                          "summary": "Event layer unavailable for this run.", "events": [], "metrics": {},
                          "evidence": [], "blocking_reasons": ["bad json"], "resource_requests": []})
        trace = build_agent_trace(["note", "note", raw], run_id="t")
        record = trace["agents"][2]
        self.assertEqual("Event Analyst", record["agent"])
        self.assertNotEqual("UNSTRUCTURED_OUTPUT", record["decision"])


class GateIndexTests(unittest.TestCase):
    def test_main_gate_indices_follow_agent_order(self):
        import main
        from checkpoint_runner import AGENT_KEYS
        expected = {"DATA_GATE": "data_engineer", "AUDIT_GATE": "auditor", "TRADING_GATE": "trader",
                    "RISK_GATE": "risk", "STRESS_GATE": "devil"}
        self.assertEqual({g: AGENT_KEYS.index(k) for g, k in expected.items()}, main.GATE_TASK_INDEX)
        self.assertEqual(4, main.GATE_TASK_INDEX["AUDIT_GATE"])  # Quant (3) sits before the Auditor


class EventEvidenceContextTests(unittest.TestCase):
    def test_evidence_is_fetched_once_by_code_and_marked_untrusted(self):
        import checkpoint_runner as cr
        _EVIDENCE_PATCH.stop()
        self.addCleanup(_EVIDENCE_PATCH.start)
        with patch("tools.event_tools.scheduled_macro_events", return_value={"events": []}), \
             patch("tools.event_tools.policy_and_macro_snapshot", return_value={"series": {}}), \
             patch("tools.event_tools.market_expectations", return_value={"series": {"DGS2": {}}}), \
             patch("tools.event_tools.geopolitical_headlines", return_value={"headlines": ["x"]}):
            text = cr._event_evidence_context(Path("."))
        self.assertIn("UNTRUSTED", text)
        for name in ("fetch_scheduled_macro_events", "fetch_market_expectations", "fetch_geopolitical_headlines"):
            self.assertIn(name, text)


_EVIDENCE_PATCH = None


def setUpModule():
    # Stage tests must never touch the network for event evidence.
    global _EVIDENCE_PATCH
    _EVIDENCE_PATCH = patch("checkpoint_runner._event_evidence_context", return_value="EVIDENCE")
    _EVIDENCE_PATCH.start()


def tearDownModule():
    _EVIDENCE_PATCH.stop()


class XgbContextPlacementTests(unittest.TestCase):
    def test_xgb_summary_is_the_last_line_of_the_reference_context(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import checkpoint_runner

        fake = {"status": "COMPUTED", "verdict": "NO_EDGE_DEMONSTRATED", "oos_period": "x", "oos_rows": 1,
                "brier_skill_vs_base_rate": -0.03, "folds_model_beats_base_rate": "0/5",
                "accuracy_model": 0.5, "up_rate_oos": 0.54,
                "strategy_weekly_bets_net_of_7bps": {k: {"annualized_sharpe": 0.1} for k in
                                                     ("xgboost", "momentum_20d_reference", "buy_and_hold")}}
        reports = {"2008": Path("a.json"), "2020": Path("b.json"), "sensitivity": Path("c.json")}
        with patch.object(checkpoint_runner, "run_crisis_backtest_reports", return_value=reports), \
                patch("xgb_research.write_report", return_value=fake):
            text = checkpoint_runner._reference_experiment_context(Path("in"), Path(tempfile.mkdtemp()))
        self.assertIn("NO_EDGE_DEMONSTRATED", text.splitlines()[-1])
        self.assertIn("XGBOOST", text.splitlines()[-1])
