"""Parse the Cleveland Fed Inflation Nowcasting page into one point-in-time snapshot row.

The page publishes the model nowcast for the next unreleased month(s); history is not offered as a
file, so a daily snapshot is the only way to build a point-in-time record (what the market-style
nowcast said BEFORE each release). Parsing fails closed: if the expected tables or headers are not
found, nothing is returned or invented. Research data only; paper-only, UNVALIDATED.
"""
from __future__ import annotations

from datetime import date
from html.parser import HTMLParser

COLUMNS = ("CPI", "Core CPI", "PCE", "Core PCE")
FIELD_PREFIX = {"CPI": "cpi", "Core CPI": "core_cpi", "PCE": "pce", "Core PCE": "core_pce"}
SECTIONS = (("month-over-month", "mom"), ("year-over-year", "yoy"))


class NowcastParseError(ValueError):
    pass


class _TableCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict] = []  # {"heading": str, "rows": list[list[str]]}
        self._text_before: list[str] = []
        self._in_table = False
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._current: dict | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._in_table = True
            heading = " ".join(" ".join(self._text_before[-6:]).split()).lower()
            self._current = {"heading": heading, "rows": []}
        elif tag == "tr" and self._in_table:
            self._row = []
        elif tag in {"td", "th"} and self._in_table:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None and self._current is not None:
            if self._row:
                self._current["rows"].append(self._row)
            self._row = None
        elif tag == "table" and self._current is not None:
            self.tables.append(self._current)
            self._current, self._in_table = None, False
            self._text_before = []

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)
        elif not self._in_table and data.strip():
            self._text_before.append(data.strip())


def _number(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_nowcast_snapshot(html: str, snapshot_date: date) -> dict[str, str]:
    """One row: date + the first unreleased month's MoM and YoY nowcast for CPI/Core CPI/PCE/Core PCE."""
    collector = _TableCollector()
    collector.feed(html)
    row: dict[str, str] = {"date": snapshot_date.isoformat()}
    for keyword, suffix in SECTIONS:
        table = next((t for t in collector.tables if keyword in t["heading"]
                      and t["rows"] and [c.strip() for c in t["rows"][0][:5]] == ["Month", *COLUMNS]), None)
        if table is None:
            raise NowcastParseError(f"nowcast table not found: {keyword}")
        header = table["rows"][0]
        # First data row with all four values present = the nearest still-unreleased month.
        for cells in table["rows"][1:]:
            if len(cells) < 5:
                continue
            values = [_number(c) for c in cells[1:5]]
            if all(v is not None for v in values):
                row[f"month_{suffix}"] = cells[0]
                for name, value in zip(COLUMNS, values):
                    row[f"{FIELD_PREFIX[name]}_{suffix}"] = f"{value:.2f}"
                if len(header) > 5 and len(cells) > 5:
                    row[f"updated_{suffix}"] = cells[5]
                break
        else:
            raise NowcastParseError(f"no complete nowcast row: {keyword}")
    return row
