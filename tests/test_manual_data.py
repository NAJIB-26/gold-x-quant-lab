from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.manual_data import save_manual_csv


class ManualDataTests(unittest.TestCase):
    def test_fred_csv_is_canonicalized_and_labeled_user_provided(self):
        csv_data = "date,value\n2025-01-03,4.1\n2025-01-02,4.0\n"
        with tempfile.TemporaryDirectory() as directory:
            result = save_manual_csv("DFII10", csv_data, directory)
            path = Path(result["file"])
            manifest = json.loads(path.with_suffix(".manifest.json").read_text())
            self.assertEqual(2, result["rows"])
            self.assertEqual("USER_PROVIDED", manifest["source_class"])
            self.assertFalse(manifest["independently_verified"])
            self.assertEqual("2025-01-02", manifest["first_observation_date"])
            self.assertEqual("PASS", manifest["validation"]["status"])
            self.assertIn("date,value", path.read_text())

    def test_gold_csv_rejects_invalid_candle_relationships(self):
        csv_data = (
            "datetime,open,high,low,close\n"
            "2025-01-02,10,9,8,8.5\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "high"):
                save_manual_csv("XAU_USD", csv_data, directory)

    def test_missing_required_series_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "value"):
                save_manual_csv("DGS10", "date,price\n2025-01-02,4.1\n", directory)

    def test_duplicate_dates_are_rejected(self):
        csv_data = "date,value\n2025-01-02,4.0\n2025-01-02,4.1\n"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "أكثر من صف"):
                save_manual_csv("T10YIE", csv_data, directory)


if __name__ == "__main__":
    unittest.main()
