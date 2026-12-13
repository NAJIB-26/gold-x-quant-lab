"""Capital/risk event ledger facade using the phase-3 hash-chained ledger."""
from __future__ import annotations

from paper_execution_ledger import PaperExecutionLedger


class PaperCapitalLedger(PaperExecutionLedger):
    """Specialized name for risk and capital events; storage semantics are shared."""

    pass
