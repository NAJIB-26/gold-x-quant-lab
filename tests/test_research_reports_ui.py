import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import research_reports_ui as ui
from forecast_ui import latest_event_aggregate


def _touch(path: Path, age: float) -> None:
    stamp = time.time() - age
    os.utime(path, (stamp, stamp))


def _make_run(root: Path, name: str, age: float, *, event=None, xgb=None, register=None, layout="streamlit") -> Path:
    run = root / name if layout == "streamlit" else root / "checkpoints" / name
    (run / "checkpoints").mkdir(parents=True)
    if event is not None:
        (run / "checkpoints" / "03_event_analyst.json").write_text(json.dumps({"output": event}))
    if xgb is not None:
        (run / "model").mkdir()
        (run / "model" / "xgb_report.json").write_text(json.dumps(xgb))
    if register is not None:
        (run / "events").mkdir()
        (run / "events" / "event_register.json").write_text(json.dumps(register))
    _touch(run, age)
    return run


class LoaderTests(unittest.TestCase):
    def test_newest_run_with_data_wins_and_both_layouts_are_found(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _make_run(root, "streamlit_old", 300, event={"status": "PASS", "summary": "old"})
            _make_run(root, "streamlit_new", 10, event={"status": "BLOCKED", "summary": "new"})
            _make_run(root, "20261201T000000Z", 100, event={"status": "PASS", "summary": "main"}, layout="main")
            run_dir, stage = ui.latest_with(root, ui.load_event_stage)
            self.assertEqual("streamlit_new", run_dir.name)
            self.assertEqual("BLOCKED", stage["status"])
            self.assertEqual(3, len(ui.run_dirs(root)))

    def test_missing_or_corrupt_files_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = _make_run(root, "streamlit_a", 5)
            (run / "checkpoints" / "03_event_analyst.json").write_text("{not json")
            self.assertIsNone(ui.latest_with(root, ui.load_event_stage))
            self.assertIsNone(ui.latest_with(root / "nowhere", ui.load_xgb_report))


class TableTests(unittest.TestCase):
    def test_event_table_keeps_priced_in_and_phase(self):
        table = ui.event_table([{"event_type": "CENTRAL_BANK", "title": "FOMC", "impact_coefficient": -0.2,
                                 "priced_in": "FULLY_PRICED", "phase": "PRE_EVENT", "horizon": "1w"}])
        self.assertEqual("FULLY_PRICED", table.loc[0, "priced_in"])
        self.assertEqual("PRE_EVENT", table.loc[0, "phase"])

    def test_xgb_tables(self):
        report = {"folds": [{"test_start": "2020-01-01", "brier_model": 0.26}],
                  "strategy_weekly_bets_net_of_7bps": {"xgboost": {"bets": 10}, "buy_and_hold": {"bets": 10}}}
        self.assertEqual(1, len(ui.fold_table(report)))
        self.assertEqual({"xgboost", "buy_and_hold"}, set(ui.strategy_table(report)["strategy"]))
        self.assertTrue(ui.aggregate_table({"by_horizon": {"1w": {"vol_multiplier": 1.2}}}).shape[0] == 1)


class OverlayLayoutTests(unittest.TestCase):
    def test_streamlit_run_layout_is_found_by_the_forecast_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _make_run(root, "streamlit_ok", 50, register={"status": "PASS", "aggregate": {"by_horizon": {}}})
            _make_run(root, "streamlit_blocked", 5, register={"status": "BLOCKED", "aggregate": None})
            found = latest_event_aggregate(root)
            self.assertEqual("streamlit_ok", found[1])
            self.assertIsNone(latest_event_aggregate(root / "empty"))


if __name__ == "__main__":
    unittest.main()
