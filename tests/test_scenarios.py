import unittest

from scenarios import PriceScenario, validate_scenarios


class ScenarioTests(unittest.TestCase):
    def test_valid_research_scenario(self):
        item = PriceScenario(
            horizon="3m",
            scenario="base",
            low=2000.0,
            high=2400.0,
            rationale="Range is a research hypothesis, not a validated forecast.",
            evidence=[{"type": "file", "description": "research note"}],
        )
        self.assertEqual(item.validate(), [])
        self.assertFalse(item.validated)

    def test_invalid_bounds_are_rejected(self):
        errors = validate_scenarios([{
            "horizon": "3m",
            "scenario": "base",
            "low": 2500.0,
            "high": 2000.0,
            "rationale": "invalid",
            "evidence": [{"type": "file"}],
        }])
        self.assertTrue(any("low" in error for error in errors))

    def test_validated_flag_is_not_allowed_here(self):
        errors = validate_scenarios([{
            "horizon": "daily",
            "scenario": "bullish",
            "low": 1.0,
            "high": 2.0,
            "rationale": "research only",
            "evidence": [{"type": "metric"}],
            "validated": True,
        }])
        self.assertTrue(any("validated scenarios" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
