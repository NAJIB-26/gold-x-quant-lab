import json
import os
import unittest
from unittest.mock import patch

import requests

from llm_router import (
    FallbackLLM,
    PROVIDERS,
    _free_openrouter_models,
    _normalize_messages,
    _openrouter_model_candidates,
    provider_supports_tools,
    tools_preflight,
)


class FakeResponse:
    def __init__(self, status_code, payload, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class LLMRouterTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            key: os.environ.get(key)
            for key in (
                "OPENROUTER_API_KEY",
                "MODEL_OPENROUTER",
                "LLM_PROVIDER_ORDER",
                "OPENROUTER_MAX_FREE_MODELS",
                "GROQ_API_KEY",
                "MODEL_GROQ",
                "GEMINI_API_KEY",
                "MODEL_GEMINI",
                "LLM_MAX_INPUT_CHARS",
                "LLM_MAX_OUTPUT_TOKENS",
            )
        }
        os.environ["OPENROUTER_API_KEY"] = "test-key"
        os.environ["MODEL_OPENROUTER"] = "auto"
        os.environ["LLM_PROVIDER_ORDER"] = "openrouter"
        os.environ["OPENROUTER_MAX_FREE_MODELS"] = "3"

    def tearDown(self):
        for key, value in self.env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_free_catalog_filters_pricing_and_tool_support(self):
        catalog = FakeResponse(200, {"data": [
            {"id": "paid/model", "pricing": {"prompt": "0.1", "completion": "0.1"}, "supported_parameters": ["tools"]},
            {"id": "free/no-tools", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": ["tool_choice"]},
            {"id": "free/tools", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": ["tools"]},
        ]})
        with patch("llm_router.requests.get", return_value=catalog):
            self.assertEqual(["free/tools"], _free_openrouter_models("test-key", tools_requested=True, timeout=10))
            self.assertEqual(["free/no-tools", "free/tools"], _free_openrouter_models("test-key", tools_requested=False, timeout=10))

    def test_openrouter_free_router_is_used_as_single_candidate(self):
        os.environ["MODEL_OPENROUTER"] = "openrouter/free"
        with patch("llm_router._free_openrouter_models") as discover:
            self.assertEqual(
                ["openrouter/free"],
                _openrouter_model_candidates(
                    PROVIDERS["openrouter"], tools_requested=True, timeout=10
                ),
            )
        discover.assert_not_called()

    def test_groq_chat_model_supports_tools_but_asr_and_guard_models_do_not(self):
        self.assertTrue(provider_supports_tools("groq", "llama-3.3-70b-versatile"))
        self.assertFalse(provider_supports_tools("groq", "whisper-large-v3"))
        self.assertFalse(provider_supports_tools("groq", "meta-llama/llama-guard-4-12b"))

    def test_tools_preflight_ready_for_groq_chat_model(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "llama-3.3-70b-versatile"
        result = tools_preflight()
        self.assertTrue(result["ok"])
        self.assertEqual("READY", result["status"])
        self.assertEqual(["groq"], result["tool_capable"])
        groq = result["providers"][0]
        self.assertEqual("READY", groq["status"])
        self.assertTrue(groq["key_configured"])
        self.assertEqual("llama-3.3-70b-versatile", groq["model"])
        self.assertFalse(result["live_access_verified"])
        self.assertNotIn("test-groq", json.dumps(result))

    def test_tools_preflight_reports_missing_key_without_exposing_value(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq"
        os.environ["GROQ_API_KEY"] = ""
        os.environ["MODEL_GROQ"] = "llama-3.3-70b-versatile"
        result = tools_preflight()
        self.assertFalse(result["ok"])
        self.assertEqual("NO_PROVIDER_CONFIGURED", result["status"])
        self.assertEqual("MISSING_KEY", result["providers"][0]["status"])
        self.assertFalse(result["providers"][0]["key_configured"])
        self.assertNotIn("GROQ_API_KEY_VALUE", json.dumps(result))

    def test_tools_preflight_reports_missing_model(self):
        # Groq/Gemini/OpenRouter ship default chains; cerebras has none.
        os.environ["LLM_PROVIDER_ORDER"] = "cerebras"
        os.environ["CEREBRAS_API_KEY"] = "test-cerebras"
        os.environ["MODEL_CEREBRAS"] = ""
        self.addCleanup(os.environ.pop, "CEREBRAS_API_KEY", None)
        result = tools_preflight()
        self.assertFalse(result["ok"])
        self.assertEqual("NO_PROVIDER_CONFIGURED", result["status"])
        self.assertEqual("MISSING_MODEL", result["providers"][0]["status"])
        self.assertIn("MODEL_CEREBRAS", result["providers"][0]["reason"])

    def test_tools_preflight_reports_both_key_and_model_missing(self):
        os.environ["LLM_PROVIDER_ORDER"] = "cerebras"
        os.environ["CEREBRAS_API_KEY"] = ""
        os.environ["MODEL_CEREBRAS"] = ""
        result = tools_preflight()
        self.assertEqual("MISSING_KEY_AND_MODEL", result["providers"][0]["status"])

    def test_tools_preflight_reports_unsupported_provider_tool_adapter(self):
        os.environ["LLM_PROVIDER_ORDER"] = "gemini"
        os.environ["GEMINI_API_KEY"] = "test-gemini"
        os.environ["MODEL_GEMINI"] = "gemini-2.5-flash"
        result = tools_preflight()
        self.assertFalse(result["ok"])
        self.assertEqual("NO_TOOL_PROVIDER", result["status"])
        self.assertEqual("UNSUPPORTED_TOOL_CALLING", result["providers"][0]["status"])

    def test_tools_preflight_reports_unknown_provider(self):
        os.environ["LLM_PROVIDER_ORDER"] = "typo-provider"
        result = tools_preflight()
        self.assertEqual("NO_PROVIDER_CONFIGURED", result["status"])
        self.assertEqual("UNKNOWN_PROVIDER", result["providers"][0]["status"])

    def test_tools_preflight_rejects_non_chat_groq_model(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "whisper-large-v3"
        result = tools_preflight()
        self.assertFalse(result["ok"])
        self.assertEqual("NO_TOOL_PROVIDER", result["status"])
        self.assertEqual("NON_CHAT_MODEL", result["providers"][0]["status"])

    def test_tools_preflight_uses_later_tool_capable_fallback(self):
        os.environ["LLM_PROVIDER_ORDER"] = "gemini,groq"
        os.environ["GEMINI_API_KEY"] = "test-gemini"
        os.environ["MODEL_GEMINI"] = "gemini-2.5-flash"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "llama-3.3-70b-versatile"
        result = tools_preflight()
        self.assertTrue(result["ok"])
        self.assertEqual(["groq"], result["tool_capable"])
        self.assertEqual(
            ["UNSUPPORTED_TOOL_CALLING", "READY"],
            [item["status"] for item in result["providers"]],
        )

    def test_groq_tool_round_trip_executes_and_returns_tool_result(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq,openrouter"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "llama-3.3-70b-versatile"
        responses = [
            FakeResponse(200, {"id": "first", "model": "llama-3.3-70b-versatile", "choices": [{
                "message": {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call-1", "type": "function", "function": {
                        "name": "echo", "arguments": "{\"value\":\"ok\"}"
                    }
                }]}
            }]}),
            FakeResponse(200, {"id": "second", "model": "llama-3.3-70b-versatile", "choices": [{
                "message": {"role": "assistant", "content": "done"}
            }]})
        ]
        calls = []
        def echo(value):
            calls.append(value)
            return value
        with patch("llm_router.requests.post", side_effect=responses) as post:
            llm = FallbackLLM(timeout=10)
            result = llm.call(
                "do it", tools=[{"type": "function", "function": {"name": "echo"}}],
                available_functions={"echo": echo},
                tool_choice={"type": "function", "function": {"name": "echo"}},
            )
        self.assertEqual("done", result)
        self.assertEqual(["ok"], calls)
        self.assertEqual("groq", llm.last_provider)
        self.assertEqual({"type": "function", "function": {"name": "echo"}}, post.call_args_list[0].kwargs["json"]["tool_choice"])
        self.assertNotIn("tool_choice", post.call_args_list[1].kwargs["json"])

    def test_groq_retries_tpm_limit_after_provider_wait_hint(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "openai/gpt-oss-20b"
        os.environ["LLM_MAX_OUTPUT_TOKENS"] = "8192"
        responses = [
            FakeResponse(429, {"error": {"message": "Rate limit reached. Please try again in 3.96s."}}),
            FakeResponse(200, {"choices": [{"message": {"content": "LLM_OK"}}]}),
        ]
        with patch("llm_router.requests.post", side_effect=responses) as post, patch(
            "llm_router.time.sleep"
        ) as sleep:
            llm = FallbackLLM(timeout=10)
            result = llm.call("Reply with exactly: LLM_OK")

        self.assertEqual("LLM_OK", result)
        self.assertEqual("groq", llm.last_provider)
        self.assertEqual(2, post.call_count)
        sleep.assert_called_once_with(3.96)
        self.assertEqual(900, post.call_args.kwargs["json"]["max_tokens"])

    def test_groq_fixed_otpm_capacity_error_skips_same_request_retries(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "qwen/qwen3.8-27b"
        response = FakeResponse(429, {"error": {
            "message": "Request too large: output tokens per minute Limit 1000, Requested 1487; reduce max_tokens.",
            "type": "tokens", "code": "rate_limit_exceeded",
        }})
        with patch("llm_router.requests.post", return_value=response) as post, patch(
            "llm_router.time.sleep"
        ) as sleep:
            llm = FallbackLLM(timeout=10)
            with self.assertRaisesRegex(RuntimeError, "non_retryable_fixed_capacity"):
                llm.call("Reply briefly")

        self.assertEqual(1, post.call_count)
        sleep.assert_not_called()

    def test_groq_fixed_capacity_error_moves_to_fallback_provider(self):
        os.environ["LLM_PROVIDER_ORDER"] = "groq,openrouter"
        os.environ["GROQ_API_KEY"] = "test-groq"
        os.environ["MODEL_GROQ"] = "qwen/qwen3.8-27b"
        os.environ["MODEL_OPENROUTER"] = "test/fallback-model"
        fixed_limit = FakeResponse(429, {"error": {
            "message": "Request too large for output tokens per minute: Limit 1000, Requested 1487",
            "code": "rate_limit_exceeded",
        }})
        success = FakeResponse(200, {"choices": [{"message": {"content": "LLM_OK"}}]})
        with patch("llm_router.requests.post", side_effect=[fixed_limit, success]) as post:
            llm = FallbackLLM(timeout=10)
            self.assertEqual("LLM_OK", llm.call("Reply briefly"))

        self.assertEqual(2, post.call_count)
        self.assertEqual("qwen/qwen3.8-27b", post.call_args_list[0].kwargs["json"]["model"])
        self.assertEqual("test/fallback-model", post.call_args_list[1].kwargs["json"]["model"])
        self.assertEqual(900, post.call_args_list[0].kwargs["json"]["max_tokens"])
        self.assertEqual(2048, post.call_args_list[1].kwargs["json"]["max_tokens"])
        self.assertEqual("openrouter", llm.last_provider)

    def test_message_normalization_enforces_total_char_limit(self):
        os.environ["LLM_MAX_INPUT_CHARS"] = "100"
        messages = [
            {"role": "system", "content": "S" * 1000},
            {"role": "assistant", "content": "M" * 1000},
            {"role": "user", "content": "U" * 1000},
        ]
        normalized = _normalize_messages(messages)
        total_chars = sum(len(item.get("content", "")) for item in normalized)
        self.assertLessEqual(total_chars, 100)

        os.environ["LLM_MAX_INPUT_CHARS"] = "20000"
        long_messages = [
            {"role": "system", "content": "S" * 15000},
            {"role": "assistant", "content": "M" * 15000},
            {"role": "user", "content": "U" * 15000},
        ]
        capped = _normalize_messages(long_messages)
        self.assertLessEqual(sum(len(item.get("content", "")) for item in capped), 8000)

    def test_router_rotates_free_models_after_retryable_failure(self):
        catalog = FakeResponse(200, {"data": [
            {"id": "free/first", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": []},
            {"id": "free/second", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": []},
        ]})
        responses = [
            FakeResponse(429, {"error": {"message": "temporarily rate-limited"}}),
            FakeResponse(200, {"id": "ok", "model": "free/second", "choices": [{"message": {"content": "LLM_OK"}}]}),
        ]

        with patch("llm_router.requests.get", return_value=catalog), patch(
            "llm_router.requests.post", side_effect=responses
        ) as post:
            llm = FallbackLLM(timeout=10)
            result = llm.call("Reply with exactly: LLM_OK")

        self.assertEqual("LLM_OK", result)
        self.assertEqual("openrouter", llm.last_provider)
        self.assertEqual("free/second", llm.last_model)
        self.assertEqual(2, post.call_count)
        self.assertEqual("free/first", post.call_args_list[0].kwargs["json"]["model"])
        self.assertEqual("free/second", post.call_args_list[1].kwargs["json"]["model"])


class ModelChainTests(unittest.TestCase):
    ENV = {"LLM_PROVIDER_ORDER": "groq", "GROQ_API_KEY": "k"}

    def _ok(self, model):
        return FakeResponse(200, {"id": "x", "model": model, "choices": [{
            "message": {"role": "assistant", "content": "{}"}}]})

    def test_default_groq_chain_is_strongest_first(self):
        import llm_router
        with patch.dict(os.environ, {"MODEL_GROQ": ""}, clear=False):
            self.assertEqual(
                ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
                llm_router.provider_models(llm_router.PROVIDERS["groq"]),
            )

    def test_comma_list_is_parsed_deduplicated_and_non_chat_models_dropped(self):
        import llm_router
        with patch.dict(os.environ, {"MODEL_GROQ": " a/x , b/y,a/x,whisper-large-v3 ,"}, clear=False):
            self.assertEqual(["a/x", "b/y"], llm_router.provider_models(llm_router.PROVIDERS["groq"]))

    def test_groq_rotates_to_next_model_when_daily_quota_is_exhausted(self):
        responses = [
            FakeResponse(429, {"error": {"message": "Rate limit reached for tokens per day (TPD): Limit 200000"}}),
            self._ok("qwen/qwen3.8-27b"),
        ]
        with patch.dict(os.environ, {**self.ENV, "MODEL_GROQ": ""}, clear=False), patch(
            "llm_router.time.sleep"
        ), patch("llm_router.requests.post", side_effect=responses) as post:
            llm = FallbackLLM(timeout=10)
            llm.call("hi")
        models = [c.kwargs["json"]["model"] for c in post.call_args_list]
        self.assertEqual("openai/gpt-oss-120b", models[0])
        self.assertEqual("qwen/qwen3.8-27b", models[-1])
        self.assertEqual("qwen/qwen3.8-27b", llm.last_model)

    def test_reasoning_effort_only_sent_to_gpt_oss_in_chain(self):
        responses = [FakeResponse(404, {"error": {"message": "model_not_found"}}), self._ok("qwen/qwen3.8-27b")]
        with patch.dict(os.environ, {**self.ENV, "MODEL_GROQ": ""}, clear=False), patch(
            "llm_router.requests.post", side_effect=responses
        ) as post:
            FallbackLLM(timeout=10).call("hi")
        first, second = (c.kwargs["json"] for c in post.call_args_list)
        self.assertEqual("low", first.get("reasoning_effort"))
        self.assertNotIn("reasoning_effort", second)

    def test_preflight_lists_chain_and_uses_primary_model(self):
        with patch.dict(os.environ, {**self.ENV, "MODEL_GROQ": ""}, clear=False):
            result = tools_preflight()
        entry = result["providers"][0]
        self.assertEqual("READY", entry["status"])
        self.assertEqual("openai/gpt-oss-120b", entry["model"])
        self.assertEqual(3, len(entry["models"]))

    def test_pinned_openrouter_comma_list_keeps_order(self):
        import llm_router
        with patch.dict(os.environ, {"MODEL_OPENROUTER": "a/one:free, b/two:free", "OPENROUTER_API_KEY": "k"}, clear=False):
            self.assertEqual(
                ["a/one:free", "b/two:free"],
                llm_router._openrouter_model_candidates(
                    llm_router.PROVIDERS["openrouter"], tools_requested=True, timeout=5),
            )


if __name__ == "__main__":
    unittest.main()


class DefaultProviderOrderTests(unittest.TestCase):
    def test_gemini_has_default_model_and_default_order(self):
        import llm_router
        self.assertEqual("groq,gemini,openrouter", llm_router.DEFAULT_PROVIDER_ORDER)
        self.assertTrue(llm_router.PROVIDERS["gemini"].default_model)


class GroqReasoningEffortTests(unittest.TestCase):
    def test_gpt_oss_gets_low_reasoning_effort_other_models_do_not(self):
        for model, expected in (("openai/gpt-oss-20b", "low"), ("llama-3.3-70b-versatile", None)):
            with patch.dict(os.environ, {
                "LLM_PROVIDER_ORDER": "groq", "GROQ_API_KEY": "k", "MODEL_GROQ": model,
            }, clear=False):
                response = FakeResponse(200, {"id": "x", "model": model, "choices": [{
                    "message": {"role": "assistant", "content": "{}"}}]})
                with patch("llm_router.requests.post", return_value=response) as post:
                    FallbackLLM(timeout=10).call("hi")
                self.assertEqual(expected, post.call_args.kwargs["json"].get("reasoning_effort"))
