import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import xgb_research as xr


def _write_inputs(root: Path, days: int = 1800, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=days)
    close = 1500 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, days)))
    pd.DataFrame({"datetime": dates, "close": close}).to_csv(root / "XAU_USD.csv", index=False)
    for name, level in (("DFII10", 0.5), ("DGS10", 2.5), ("DGS2", 1.5), ("T10YIE", 2.0)):
        values = level + np.cumsum(rng.normal(0, 0.02, days))
        pd.DataFrame({"date": dates, "value": values}).to_csv(root / f"{name}.csv", index=False)


class PurgedSplitTests(unittest.TestCase):
    def test_train_never_overlaps_test_label_window_and_respects_embargo(self):
        n = 2000
        for train, test in xr.purged_walk_forward_splits(n):
            self.assertGreaterEqual(test[0] - train[-1], xr.HORIZON + 1 + xr.EMBARGO)
            self.assertTrue(train.max() < test.min())
        last = list(xr.purged_walk_forward_splits(n))[-1][1]
        self.assertEqual(n - 1, last[-1])  # the final block reaches the end of the sample

    def test_too_small_sample_is_rejected(self):
        with self.assertRaises(xr.ModelDataError):
            list(xr.purged_walk_forward_splits(500))


class LeakageTests(unittest.TestCase):
    def test_features_at_t_do_not_change_when_the_future_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_inputs(root)
            gold = xr._read_gold(root / "XAU_USD.csv")
            fred = {n: xr._read_fred(root / f"{n}.csv") for n in xr.FRED_SERIES}
            base = xr.build_dataset(gold, fred)
            cut = 1200
            gold2 = gold.copy()
            gold2.iloc[cut + 1:] *= 3.0  # rewrite everything after session `cut`
            fred2 = {n: s.copy() for n, s in fred.items()}
            for s in fred2.values():
                s.iloc[cut + 1:] += 5.0
            altered = xr.build_dataset(gold2, fred2)
            for col in xr.FEATURES:
                a, b = base[col].iloc[:cut + 1], altered[col].iloc[:cut + 1]
                pd.testing.assert_series_equal(a, b, check_names=False)

    def test_label_starts_at_next_close_not_the_decision_close(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_inputs(root)
            gold = xr._read_gold(root / "XAU_USD.csv")
            data = xr.build_dataset(gold, {n: xr._read_fred(root / f"{n}.csv") for n in xr.FRED_SERIES})
            t = 100
            expected = gold.iloc[t + 1 + xr.HORIZON] / gold.iloc[t + 1] - 1
            self.assertAlmostEqual(expected, data["fwd_return"].iloc[t])


class ExperimentTests(unittest.TestCase):
    def test_report_is_deterministic_labelled_and_never_auto_promoted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_inputs(root)
            first = xr.write_report(root, root / "o1")
            second = xr.write_report(root, root / "o2")
            self.assertEqual("COMPUTED", first["status"])
            self.assertEqual(json.dumps(first, sort_keys=True, default=float), json.dumps(second, sort_keys=True, default=float))
            self.assertTrue(first["paper_only"] and not first["live_execution_allowed"])
            self.assertEqual("UNVALIDATED", first["evidence_status"])
            self.assertIn(first["verdict"], {"NO_EDGE_DEMONSTRATED", "CANDIDATE_FOR_HUMAN_REVIEW"})
            self.assertFalse(first["protocol"]["tuning_on_test"])
            self.assertTrue((root / "o1" / "xgb_report.json").exists())

    def test_random_walk_data_shows_no_edge(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _write_inputs(root, days=2500, seed=5)
            self.assertEqual("NO_EDGE_DEMONSTRATED", xr.run_experiment(root)["verdict"])

    def test_missing_inputs_block_without_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            report = xr.run_experiment(d)
        self.assertEqual("BLOCKED", report["status"])
        self.assertNotIn("brier_skill_vs_base_rate", report)
