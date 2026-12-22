"""Build the research-only probabilistic forecast from a verified XAU_USD daily CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forecast_engine import build_forecast, load_prices, promotion_status, write_forecast  # noqa: E402
from forecast_registry import log_forecasts, resolve_forecasts, resolved_by_label  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, help="XAU_USD daily CSV (datetime/date + close)")
    parser.add_argument("--out", default="artifacts/forecasts")
    parser.add_argument("--live-price", type=float, default=None, help="optional manual/live price for the daily fan")
    args = parser.parse_args()
    prices = load_prices(args.prices)
    document = build_forecast(prices, live_price=args.live_price)
    registry = Path(args.out) / "registry"
    log_forecasts(document, registry)
    resolve_forecasts(prices, registry)
    by_label = resolved_by_label(registry)
    for item in document["horizons"]:
        item["promotion"] = promotion_status(by_label.get(item["label"], []))
    path = write_forecast(document, args.out)
    print(f"Wrote {path} (experimental; paper only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
