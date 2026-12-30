import unittest
from datetime import date

from inflation_nowcast import NowcastParseError, parse_nowcast_snapshot


def _table(rows):
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return ("<table><tr><th>Month</th><th>CPI</th><th>Core CPI</th><th>PCE</th><th>Core PCE</th>"
            "<th>Updated</th></tr>" + body + "</table>")


def _page(mom_rows, yoy_rows):
    return ("<h2>Month-over-month percent change</h2>" + _table(mom_rows)
            + "<h2>Year-over-year percent change</h2>" + _table(yoy_rows))


class NowcastParserTests(unittest.TestCase):
    def test_first_complete_row_of_each_table_is_used(self):
        html = _page([["2026:Nov", "", "", "", "", ""], ["2026:Dec", "0.25", "0.30", "0.21", "0.28", "12/30"]],
                     [["2026:Dec", "2.9", "3.1", "2.7", "3.4", "12/30"]])
        row = parse_nowcast_snapshot(html, date(2026, 12, 31))
        self.assertEqual("2026-12-31", row["date"])
        self.assertEqual("2026:Dec", row["month_mom"])
        self.assertEqual("0.25", row["cpi_mom"])
        self.assertEqual("3.40", row["core_pce_yoy"])

    def test_layout_change_fails_closed(self):
        with self.assertRaises(NowcastParseError):
            parse_nowcast_snapshot("<html><body><p>moved</p></body></html>", date(2026, 12, 31))
        with self.assertRaises(NowcastParseError):
            parse_nowcast_snapshot(_page([["2026:Dec", "", "", "", "", ""]], [["2026:Dec", "1", "1", "1", "1", ""]]),
                                   date(2026, 12, 31))


if __name__ == "__main__":
    unittest.main()
