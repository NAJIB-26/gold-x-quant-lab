import json
import os
import unittest
from unittest.mock import patch

import requests

from llm_router import FallbackLLM, _free_openrouter_models


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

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
            {"id": "free/no-tools", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": []},
            {"id": "free/tools", "pricing": {"prompt": "0", "completion": "0"}, "supported_parameters": ["tools"]},
        ]})
        with patch("llm_router.requests.get", return_value=catalog):
            self.assertEqual(["free/tools"], _free_openrouter_models("test-key", tools_requested=True, timeout=10))
            self.assertEqual(["free/no-tools", "free/tools"], _free_openrouter_models("test-key", tools_requested=False, timeout=10))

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


if __name__ == "__main__":
    unittest.main()
