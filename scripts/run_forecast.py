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
    parser.add_argument("--events", default=None, help="event_register.json from a run; writes a vol-overlay forecast")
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
    if args.events:
        import json
        from event_impact import apply_event_overlay

        register = json.loads(Path(args.events).read_text(encoding="utf-8"))
        if register.get("aggregate"):
            overlay = apply_event_overlay(document, register["aggregate"])
            (Path(args.out) / "latest_event_overlay.json").write_text(
                json.dumps(overlay, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {path} (experimental; paper only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
