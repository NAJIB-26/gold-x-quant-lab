import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_router import FallbackLLM
from scripts.daily_budget import aggregate_ledgers, finalize, openrouter_free_usage, provider_caps, reserve
from usage_budget import BudgetExceeded, RunUsageBudget, estimate_tokens, load_current_usage_budget


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self.payload = payload
        self.text = json.dumps(payload)
        self.headers = {}

    def json(self):
        return self.payload


class UsageBudgetTests(unittest.TestCase):
    def make_ledger(self, path, *, requests_cap=2, token_cap=5000):
        ledger = {
            "schema_version": "daily_llm_budget_v1",
            "state": "reserved",
            "run_id": "test-1",
            "utc_date": "2026-12-16",
            "providers": {
                "groq": {
                    "limits": {"run": {"requests": requests_cap, "tokens": token_cap}},
                    "usage": {
                        "requests": 0, "input_tokens": 0, "output_tokens": 0,
                        "estimated_calls": 0, "models": {},
                    },
                    "pending_tokens": 0,
                }
            },
        }
        Path(path).write_text(json.dumps(ledger), encoding="utf-8")
        return ledger

    def test_arabic_estimate_is_not_lower_than_character_count(self):
        text = "استهلاك يومي للمزود"
        self.assertGreaterEqual(estimate_tokens(text), len(text))

    def test_groq_default_caps_are_model_specific(self):
        with patch.dict(os.environ, {"MODEL_GROQ": "openai/gpt-oss-20b"}, clear=True):
            self.assertEqual(
                {"daily": {"tokens": 160000, "requests": 80},
                 "run": {"tokens": 40000, "requests": 25}},
                provider_caps("groq"),
            )
        with patch.dict(os.environ, {"MODEL_GROQ": "llama-3.3-70b-versatile"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "no budget policy"):
                provider_caps("groq")

    def test_first_run_fails_closed_without_bootstrap_baseline(self):
        env = {
            "LLM_PROVIDER_ORDER": "groq", "GROQ_API_KEY": "test-only",
            "MODEL_GROQ": "openai/gpt-oss-20b", "GITHUB_RUN_ID": "test",
            "GITHUB_RUN_ATTEMPT": "1", "LLM_DAILY_GROQ_BOOTSTRAP_TOKENS": "",
            "LLM_DAILY_GROQ_BOOTSTRAP_REQUESTS": "",
        }
        with patch.dict(os.environ, env, clear=False), patch(
            "scripts.daily_budget.historical_totals", return_value=({}, False)
        ):
            with self.assertRaisesRegex(RuntimeError, "No budget artifacts exist yet"):
                reserve()

    def test_manual_override_bypasses_local_daily_caps_but_keeps_run_reserve(self):
        env = {
            "LLM_PROVIDER_ORDER": "groq", "GROQ_API_KEY": "test-only",
            "MODEL_GROQ": "openai/gpt-oss-20b", "GITHUB_EVENT_NAME": "workflow_dispatch",
            "LLM_DAILY_BUDGET_OVERRIDE": "true", "GITHUB_RUN_ID": "override-test",
            "GITHUB_RUN_ATTEMPT": "1",
        }
        totals = {"groq": {"requests": 80, "tokens": 160000}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True), patch(
            "scripts.daily_budget.historical_totals", return_value=(totals, True)
        ), patch("scripts.daily_budget.LEDGER_PATH", Path(directory) / "ledger.json"):
            ledger = reserve()
        self.assertEqual(["groq"], ledger["provider_order"])
        self.assertEqual(["groq"], ledger["budget_override"]["over_budget_providers"])
        self.assertTrue(ledger["budget_override"]["per_run_reserves_enforced"])
        self.assertEqual({"tokens": 40000, "requests": 25}, ledger["providers"]["groq"]["reserved"])

    def test_manual_override_is_ignored_for_non_dispatch_events(self):
        env = {
            "LLM_PROVIDER_ORDER": "groq", "GROQ_API_KEY": "test-only",
            "MODEL_GROQ": "openai/gpt-oss-20b", "GITHUB_EVENT_NAME": "push",
            "LLM_DAILY_BUDGET_OVERRIDE": "true", "GITHUB_RUN_ID": "push-test",
            "GITHUB_RUN_ATTEMPT": "1",
        }
        totals = {"groq": {"requests": 80, "tokens": 0}}
        with patch.dict(os.environ, env, clear=True), patch(
            "scripts.daily_budget.historical_totals", return_value=(totals, True)
        ):
            with self.assertRaisesRegex(RuntimeError, "daily requests reserve would exceed local cap"):
                reserve()

    def test_manual_override_cannot_exceed_openrouter_live_free_quota(self):
        env = {
            "LLM_PROVIDER_ORDER": "openrouter", "OPENROUTER_API_KEY": "test-only",
            "MODEL_OPENROUTER": "openrouter/free", "GITHUB_EVENT_NAME": "workflow_dispatch",
            "LLM_DAILY_BUDGET_OVERRIDE": "true", "GITHUB_RUN_ID": "openrouter-override-test",
            "GITHUB_RUN_ATTEMPT": "1",
        }
        totals = {"openrouter": {"requests": 40, "tokens": 0}}
        with patch.dict(os.environ, env, clear=True), patch(
            "scripts.daily_budget.historical_totals", return_value=(totals, True)
        ), patch("scripts.daily_budget.openrouter_free_usage", return_value=(40, 40)):
            with self.assertRaisesRegex(RuntimeError, "live provider request quota is insufficient"):
                reserve()

    def test_exhausted_per_run_request_budget_blocks_before_api_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path, requests_cap=1)
            budget = RunUsageBudget(path)
            reservation = budget.before_request("groq", "llama-test", {
                "messages": [{"role": "user", "content": "hello"}], "max_tokens": 10,
            })
            budget.record_response(reservation, FakeResponse(200, {
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                "choices": [{"message": {"content": "ok"}}],
            }))
            with self.assertRaises(BudgetExceeded):
                budget.before_request("groq", "llama-test", {
                    "messages": [{"role": "user", "content": "again"}], "max_tokens": 10,
                })

    def test_token_budget_is_reserved_before_request(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path, token_cap=8)
            budget = RunUsageBudget(path)
            with self.assertRaises(BudgetExceeded):
                budget.before_request("groq", "llama-test", {
                    "messages": [{"role": "user", "content": "a long prompt which cannot fit"}],
                    "max_tokens": 8,
                })

    def test_provider_usage_is_recorded_by_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path)
            budget = RunUsageBudget(path)
            reservation = budget.before_request("groq", "llama-test", {
                "messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
            })
            budget.record_response(reservation, FakeResponse(200, {
                "usage": {"prompt_tokens": 17, "completion_tokens": 9},
                "choices": [{"message": {"content": "done"}}],
            }))
            saved = json.loads(path.read_text(encoding="utf-8"))["providers"]["groq"]
            self.assertEqual(1, saved["usage"]["requests"])
            self.assertEqual(17, saved["usage"]["input_tokens"])
            self.assertEqual(9, saved["usage"]["output_tokens"])
            self.assertEqual(17, saved["usage"]["models"]["llama-test"]["input_tokens"])
            self.assertEqual(9, saved["usage"]["models"]["llama-test"]["output_tokens"])
            self.assertEqual(0, saved["pending_tokens"])

    def test_provider_reported_model_replaces_requested_alias_in_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path)
            budget = RunUsageBudget(path)
            reservation = budget.before_request("groq", "provider/auto", {
                "messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
            })
            budget.record_response(reservation, FakeResponse(200, {
                "model": "provider/actual-model",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "choices": [{"message": {"content": "done"}}],
            }))
            models = json.loads(path.read_text(encoding="utf-8"))["providers"]["groq"]["usage"]["models"]
            self.assertEqual(0, models["provider/auto"]["requests"])
            self.assertEqual(1, models["provider/actual-model"]["requests"])
            self.assertEqual(10, models["provider/actual-model"]["input_tokens"])

    def test_missing_usage_uses_prompt_and_response_estimates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path)
            budget = RunUsageBudget(path)
            reservation = budget.before_request("groq", "llama-test", {
                "messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
            })
            budget.record_response(reservation, FakeResponse(200, {
                "choices": [{"message": {"content": "A short answer."}}],
            }))
            saved = json.loads(path.read_text(encoding="utf-8"))["providers"]["groq"]["usage"]
            self.assertGreater(saved["input_tokens"], 0)
            self.assertGreater(saved["output_tokens"], 0)
            self.assertEqual(1, saved["estimated_calls"])

    def test_required_ledger_missing_refuses_and_optional_missing_disables(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.json")
            with patch.dict(os.environ, {
                "LLM_DAILY_BUDGET_FILE": missing,
                "LLM_DAILY_BUDGET_REQUIRED": "true",
            }):
                with self.assertRaisesRegex(RuntimeError, "refusing to call"):
                    load_current_usage_budget()
            with patch.dict(os.environ, {
                "LLM_DAILY_BUDGET_FILE": missing,
                "LLM_DAILY_BUDGET_REQUIRED": "false",
            }):
                self.assertIsNone(load_current_usage_budget())

    def test_router_records_usage_from_one_mocked_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path, token_cap=5000)
            environment = {
                "LLM_PROVIDER_ORDER": "groq",
                "GROQ_API_KEY": "test-only",
                "MODEL_GROQ": "llama-test",
                "LLM_DAILY_BUDGET_FILE": str(path),
                "LLM_DAILY_BUDGET_REQUIRED": "true",
            }
            with patch.dict(os.environ, environment), patch(
                "llm_router.requests.post",
                return_value=FakeResponse(200, {
                    "id": "test-id", "model": "llama-test",
                    "usage": {"prompt_tokens": 11, "completion_tokens": 4},
                    "choices": [{"message": {"content": "LLM_OK"}}],
                }),
            ) as post:
                llm = FallbackLLM(timeout=1)
                self.assertEqual("LLM_OK", llm.call("hello"))
            self.assertEqual(1, post.call_count)
            usage = json.loads(path.read_text(encoding="utf-8"))["providers"]["groq"]["usage"]
            self.assertEqual(11, usage["input_tokens"])
            self.assertEqual(4, usage["output_tokens"])

    def test_required_missing_ledger_prevents_router_network_call(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "LLM_PROVIDER_ORDER": "groq",
                "GROQ_API_KEY": "test-only",
                "MODEL_GROQ": "llama-test",
                "LLM_DAILY_BUDGET_FILE": str(Path(directory) / "missing.json"),
                "LLM_DAILY_BUDGET_REQUIRED": "true",
            }
            with patch.dict(os.environ, environment), patch("llm_router.requests.post") as post:
                llm = FallbackLLM(timeout=1)
                with self.assertRaisesRegex(RuntimeError, "refusing to call"):
                    llm.call("hello")
                post.assert_not_called()

    def test_failed_local_settlement_does_not_retry_paid_request(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path)
            environment = {
                "LLM_PROVIDER_ORDER": "groq",
                "GROQ_API_KEY": "test-only",
                "MODEL_GROQ": "llama-test",
                "LLM_DAILY_BUDGET_FILE": str(path),
                "LLM_DAILY_BUDGET_REQUIRED": "true",
            }
            original_save = RunUsageBudget._save
            save_calls = {"count": 0}

            def fail_settlement_save(instance):
                save_calls["count"] += 1
                if save_calls["count"] == 1:
                    return original_save(instance)
                raise OSError("disk full")

            with patch.dict(os.environ, environment), patch(
                "llm_router.requests.post",
                return_value=FakeResponse(200, {
                    "choices": [{"message": {"content": "LLM_OK"}}],
                }),
            ) as post, patch.object(RunUsageBudget, "_save", fail_settlement_save):
                llm = FallbackLLM(timeout=1)
                with self.assertRaisesRegex(OSError, "disk full"):
                    llm.call("hello")
                self.assertEqual(1, post.call_count)
            saved = json.loads(path.read_text(encoding="utf-8"))["providers"]["groq"]
            self.assertGreater(saved["pending_tokens"], 0)

    def test_finalize_preserves_tokens_for_unsettled_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            self.make_ledger(path)
            budget = RunUsageBudget(path)
            budget.before_request("groq", "llama-test", {
                "messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
            })
            with patch.dict(os.environ, {
                "GITHUB_RUN_ID": "test", "GITHUB_RUN_ATTEMPT": "1",
            }), patch("scripts.daily_budget.LEDGER_PATH", path):
                finalized = finalize()
            provider = finalized["providers"]["groq"]
            self.assertEqual(0, provider["pending_tokens"])
            self.assertGreater(provider["usage"]["unsettled_reserved_tokens"], 20)
            self.assertEqual(
                provider["usage"]["unsettled_reserved_tokens"],
                provider["usage"]["models"]["llama-test"]["unsettled_reserved_tokens"],
            )

    def test_daily_aggregation_prefers_final_and_keeps_orphan_reservation(self):
        def record(run_id, state, requests_count, tokens, headers=None, utc_date="2026-12-16"):
            return {
                "schema_version": "daily_llm_budget_v1", "run_id": run_id,
                "utc_date": utc_date, "state": state,
                "providers": {"groq": {
                    "reserved": {"requests": requests_count, "tokens": tokens},
                    "usage": {"requests": requests_count, "input_tokens": tokens, "output_tokens": 0},
                    "last_rate_limit_headers": headers or {},
                }},
            }
        result = aggregate_ledgers([
            record("run-1", "reserved", 25, 40000),
            record("run-1", "final", 2, 300, {
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "10",
            }),
            record("run-2", "reserved", 25, 40000),
            record("old-day", "final", 10, 1000, utc_date="2026-12-15"),
        ], "2026-12-16")
        self.assertEqual({"requests": 90, "tokens": 40300}, result["groq"])

    def test_openrouter_free_usage_reads_key_endpoint_without_inference(self):
        response = FakeResponse(200, {"data": {"free_model_daily_requests": {"used": 31, "limit": 50}}})
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only"}), patch(
            "scripts.daily_budget.requests.get", return_value=response
        ) as get:
            self.assertEqual((31, 50), openrouter_free_usage())
        self.assertIn("/api/v1/key", get.call_args.args[0])
        self.assertNotIn("chat/completions", get.call_args.args[0])
        self.assertEqual("Bearer test-only", get.call_args.kwargs["headers"]["Authorization"])


if __name__ == "__main__":
    unittest.main()
