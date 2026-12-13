"""Validated scenario records for research reports.

Scenarios are hypotheses with ranges, not executable signals or verified
forecasts. A scenario must carry an explicit horizon and evidence reference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


SCENARIOS = {"bearish", "base", "bullish"}
HORIZONS = {"daily", "monthly", "3m", "6m", "12m"}


@dataclass(frozen=True)
class PriceScenario:
    horizon: str
    scenario: str
    low: float
    high: float
    rationale: str
    evidence: list[dict[str, Any]]
    validated: bool = False

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.horizon not in HORIZONS:
            errors.append(f"unsupported horizon: {self.horizon}")
        if self.scenario not in SCENARIOS:
            errors.append(f"unsupported scenario: {self.scenario}")
        if self.low < 0 or self.high < 0:
            errors.append("scenario bounds must be non-negative")
        if self.low > self.high:
            errors.append("scenario low must not exceed scenario high")
        if not self.rationale.strip():
            errors.append("scenario rationale is required")
        if not self.evidence:
            errors.append("scenario evidence is required")
        if self.validated:
            errors.append("validated scenarios must be produced by a deterministic evaluator")
        return errors

    def to_dict(self) -> dict[str, Any]:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid research scenario: " + "; ".join(errors))
        return asdict(self)


def validate_scenarios(items: list[dict[str, Any]]) -> list[str]:
    """Validate a scenario list without accepting it as a trading decision."""
    errors: list[str] = []
    for index, item in enumerate(items):
        try:
            scenario = PriceScenario(**item)
        except TypeError as exc:
            errors.append(f"scenarios[{index}]: {exc}")
            continue
        errors.extend(f"scenarios[{index}]: {error}" for error in scenario.validate())
    return errors
