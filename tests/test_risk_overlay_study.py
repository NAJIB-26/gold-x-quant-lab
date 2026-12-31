import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import risk_overlay_study as ro


def _prices(n=2500, seed=4):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2007-06-01", periods=n)
    close = 1000 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    return pd.DataFrame({"date": dates, "close": close})


class OverlayTests(unittest.TestCase):
    def test_positions_use_only_past_information(self):
        close = _prices().set_index("date")["close"]
        kw = dict(target_vol=0.1, vol_window=20, trend_window=200)
        base = ro.simulate(close, ro.build_positions(close, **kw))
        changed = close.copy()
        changed.iloc[-1] *= 3  # the final price cannot alter any earlier return
        after = ro.simulate(changed, ro.build_positions(changed, **kw))
        pd.testing.assert_series_equal(base.iloc[:-1], after.iloc[:-1])

    def test_vol_target_never_levers_up_and_cuts_exposure_in_high_vol(self):
        close = _prices().set_index("date")["close"]
        pos = ro.build_positions(close, target_vol=0.05, vol_window=20, trend_window=None)
        self.assertLessEqual(float(pos.abs().max()), 1.0)
        self.assertLess(float(pos.abs().mean()), 1.0)

    def test_study_is_blocked_without_data_and_never_claims_edge_on_noise(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual("BLOCKED_DATA_MISSING", ro.run_study(d)["status"])
            prices = _prices()
            prices.rename(columns={"date": "datetime"}).to_csv(Path(d) / "XAU_USD.csv", index=False)
            report = ro.run_study(d)
        self.assertEqual("COMPUTED", report["status"])
        self.assertTrue(report["paper_only"])
        self.assertFalse(any(v["edge_survives_correction"] for v in report["passing_variants"]))

    def test_bootstrap_is_deterministic(self):
        r = _prices().set_index("date")["close"].pct_change()
        self.assertEqual(ro.block_bootstrap_p(r), ro.block_bootstrap_p(r))


if __name__ == "__main__":
    unittest.main()
