"""Experimental model and advisory decision controls.

Controls are persisted for reproducibility. Risk/CIO weights produce an advisory
score only; they never override deterministic gate results.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ControlConfig:
    provider_order: str = "openrouter"
    model: str = "deepseek/deepseek-chat"
    risk_weight: float = 0.5
    cio_weight: float = 0.5
    config_version: str = "controls_v1"
    official_gate_override_allowed: bool = False

    def validate(self) -> list[str]:
        errors = []
        if not self.provider_order.strip():
            errors.append("provider_order is required")
        if not self.model.strip():
            errors.append("model is required")
        if self.risk_weight < 0 or self.cio_weight < 0:
            errors.append("weights must be non-negative")
        if abs((self.risk_weight + self.cio_weight) - 1.0) > 1e-9:
            errors.append("risk_weight and cio_weight must sum to 1")
        if self.official_gate_override_allowed:
            errors.append("official gate override is permanently disabled")
        return errors

    def to_dict(self) -> dict[str, Any]:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid control config: " + "; ".join(errors))
        payload = asdict(self)
        payload["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["purpose"] = "experimental_advisory_only"
        return payload


def save_control_config(config: ControlConfig, path: str | Path = "artifacts/config/controls.json") -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def apply_model_config(config: ControlConfig) -> None:
    errors = config.validate()
    if errors:
        raise ValueError("Invalid control config: " + "; ".join(errors))
    os.environ["LLM_PROVIDER_ORDER"] = config.provider_order
    provider = config.provider_order.split(",")[0].strip().lower()
    model_env = {"openrouter": "MODEL_OPENROUTER", "gemini": "MODEL_GEMINI", "groq": "MODEL_GROQ", "cerebras": "MODEL_CEREBRAS", "fcc": "MODEL_FCC", "ollama": "MODEL_OLLAMA"}.get(provider)
    if model_env:
        os.environ[model_env] = config.model


def advisory_score(gates: dict[str, dict[str, Any]], config: ControlConfig) -> dict[str, Any]:
    """Return a transparent score without changing calculate_cio_decision."""
    risk = gates.get("RISK_GATE", {})
    cio = gates.get("CIO_GATE", {})
    risk_score = 1.0 if risk.get("status") == "PASS" else 0.0
    cio_score = 1.0 if cio.get("status") == "GO_FOR_FURTHER_RESEARCH" else 0.0
    return {
        "risk_component": risk_score,
        "cio_component": cio_score,
        "risk_weight": config.risk_weight,
        "cio_weight": config.cio_weight,
        "weighted_advisory_score": config.risk_weight * risk_score + config.cio_weight * cio_score,
        "official_gate_override_allowed": False,
        "interpretation": "advisory_only; deterministic CIO gate remains authoritative",
    }
