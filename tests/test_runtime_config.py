from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from llm_router import provider_requirement_names
from runtime_config import secret_typo_hints


class SecretTypoHintTests(unittest.TestCase):
    def test_grok_typo_is_reported_as_groq(self):
        hints = secret_typo_hints({"GROK_API_KEY", "LLM_PROVIDER_ORDER", "FRED_API_KEY"})
        self.assertEqual([{"found": "GROK_API_KEY", "expected": "GROQ_API_KEY"}], hints)

    def test_correct_names_are_not_reported(self):
        hints = secret_typo_hints({"GROQ_API_KEY", "MODEL_GROQ", "OPENROUTER_API_KEY", "MODEL_OPENROUTER"})
        self.assertEqual([], hints)

    def test_typo_is_not_reported_when_correct_name_also_exists(self):
        hints = secret_typo_hints({"GROK_API_KEY", "GROQ_API_KEY"})
        self.assertEqual([], hints)

    def test_lowercase_typo_is_detected(self):
        hints = secret_typo_hints({"model_grok"})
        self.assertEqual([{"found": "model_grok", "expected": "MODEL_GROQ"}], hints)


class ProviderRequirementTests(unittest.TestCase):
    def test_groq_requires_key_and_model(self):
        with patch.dict(os.environ, {"LLM_PROVIDER_ORDER": "groq"}, clear=False):
            self.assertEqual(["MODEL_GROQ", "GROQ_API_KEY"], provider_requirement_names())

    def test_fallback_order_lists_each_provider(self):
        with patch.dict(os.environ, {"LLM_PROVIDER_ORDER": "groq,openrouter"}, clear=False):
            self.assertEqual(
                ["MODEL_GROQ", "GROQ_API_KEY", "MODEL_OPENROUTER", "OPENROUTER_API_KEY"],
                provider_requirement_names(),
            )

    def test_unknown_provider_is_ignored(self):
        with patch.dict(os.environ, {"LLM_PROVIDER_ORDER": "not-a-provider"}, clear=False):
            self.assertEqual([], provider_requirement_names())


if __name__ == "__main__":
    unittest.main()
