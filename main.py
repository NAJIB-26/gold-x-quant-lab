"""Run the sequential quant-lab crew with multi-provider LLM failover."""
from __future__ import annotations

import os

from crewai import Crew, Process
from dotenv import load_dotenv

from agents import build_agents
from llm_router import configured_provider_names
from runtime_config import load_runtime_secrets
from tasks import build_tasks


REQUIRED_DATA_ENV = ("FRED_API_KEY", "TWELVE_DATA_API_KEY")


def main() -> int:
    load_dotenv()
    load_runtime_secrets()
    missing_data = [name for name in REQUIRED_DATA_ENV if not os.getenv(name)]
    providers = configured_provider_names()
    if missing_data or not providers:
        print("RESOURCE_REQUEST")
        if missing_data:
            print("Missing data credentials: " + ", ".join(missing_data))
        if not providers:
            print("Configure at least one LLM provider key+model, or start FCC/Ollama.")
        print("No crew run started; no data or LLM response was fabricated.")
        return 2

    print("LLM provider order: " + " -> ".join(providers))
    agents = build_agents()
    tasks = build_tasks(agents)
    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=False,
    )
    result = crew.kickoff()
    print("\n=== FINAL CIO REPORT ===\n")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
