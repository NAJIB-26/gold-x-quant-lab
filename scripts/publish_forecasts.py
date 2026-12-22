"""Daily job: pull registry, log today's forecasts, resolve matured ones, push the accuracy database.

Research only. Prices come from the verified private archive; nothing is fetched from a
market-data provider here.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_store  # noqa: E402
from forecast_accuracy import write_ledger_files  # noqa: E402
from forecast_engine import build_forecast, load_prices, promotion_status, write_forecast  # noqa: E402
from forecast_registry import (  # noqa: E402
    backfill_registry, log_forecasts, resolve_forecasts, resolved_by_label, verify_chain, ISSUED, RESOLVED,
)
from forecast_store import pull_registry, push_registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-push", action="store_true", help="compute locally without committing")
    parser.add_argument("--backfill-count", type=int, default=80,
                        help="retrospective origins per horizon when the registry has no backfill yet")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        csv_bytes, _manifest = audit_store.read_verified_market_series("XAU_USD")
        price_path = work / "XAU_USD.csv"
        price_path.write_bytes(csv_bytes)
        prices = load_prices(price_path)

        registry = work / "registry"
        pull_registry(registry)
        for name in (ISSUED, RESOLVED):
            if (registry / name).exists() and not verify_chain(registry / name):
                raise SystemExit(f"Registry hash chain is broken in {name}; refusing to publish.")

        backfilled = 0
        if not any(r.get("source") == "BACKFILL" for r in _read_issued(registry)):
            backfilled = backfill_registry(prices, registry, count=args.backfill_count)
        document = build_forecast(prices)
        logged = log_forecasts(document, registry, source="LIVE")
        resolve_forecasts(prices, registry)
        by_label = resolved_by_label(registry)
        for item in document["horizons"]:
            item["promotion"] = promotion_status(by_label.get(item["label"], []))
        write_forecast(document, registry)
        write_ledger_files(registry)
        print(f"backfilled={backfilled} logged_live={logged} anchor={document['anchor']['date']}")
        if args.no_push:
            return 0
        pushed = push_registry(registry, f"Forecast registry update for {document['anchor']['date']} (experimental)")
        print("published:", ", ".join(pushed))
    return 0


def _read_issued(registry: Path) -> list[dict]:
    from forecast_registry import _read
    return _read(registry / ISSUED)


if __name__ == "__main__":
    raise SystemExit(main())
