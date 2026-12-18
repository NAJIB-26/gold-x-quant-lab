"""Validation and persistence for operator-supplied market-data CSVs.

User-provided observations are treated as authorized inputs, not as independently
verified market facts. A local manifest records the source and validation limits.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import pandas as pd

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "DFII10": {
        "filename": "DFII10.csv", "date_column": "date", "required": ["date", "value"],
        "title": "DFII10 — عائد TIPS الحقيقي لأجل 10 سنوات (FRED)",
    },
    "DGS10": {
        "filename": "DGS10.csv", "date_column": "date", "required": ["date", "value"],
        "title": "DGS10 — عائد سندات الخزانة لأجل 10 سنوات (FRED)",
    },
    "DGS2": {
        "filename": "DGS2.csv", "date_column": "date", "required": ["date", "value"],
        "title": "DGS2 — عائد سندات الخزانة لأجل سنتين (FRED)",
    },
    "T10YIE": {
        "filename": "T10YIE.csv", "date_column": "date", "required": ["date", "value"],
        "title": "T10YIE — تعادل التضخم لأجل 10 سنوات (FRED)",
    },
    "XAU_USD": {
        "filename": "XAU_USD.csv", "date_column": "datetime", "required": ["datetime", "open", "high", "low", "close"],
        "title": "XAU/USD — بيانات الذهب اليومية",
    },
}


def input_dir(root: str | Path) -> Path:
    return Path(root) / "input_data"


def _decode_csv(content: bytes | str) -> pd.DataFrame:
    if isinstance(content, str):
        raw = content.encode("utf-8")
    else:
        raw = content
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError("حجم الملف يتجاوز الحد المسموح (20 MB).")
    try:
        frame = pd.read_csv(BytesIO(raw))
    except Exception as exc:
        raise ValueError("تعذر قراءة الملف كـCSV صالح بترميز UTF-8.") from exc
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    return frame


def validate_manual_csv(dataset_id: str, content: bytes | str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if dataset_id not in DATASET_SPECS:
        raise ValueError("رمز مجموعة البيانات غير مدعوم.")
    spec = DATASET_SPECS[dataset_id]
    frame = _decode_csv(content)
    missing = [column for column in spec["required"] if column not in frame.columns]
    if missing:
        raise ValueError("أعمدة مطلوبة مفقودة: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("الملف لا يحتوي على صفوف بيانات.")

    date_column = spec["date_column"]
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"عمود {date_column} يحتوي على تواريخ فارغة أو غير صالحة.")
    if dates.duplicated().any():
        raise ValueError("يوجد أكثر من صف للتاريخ نفسه؛ أزل التكرارات قبل الرفع.")
    frame[date_column] = dates.dt.strftime("%Y-%m-%dT%H:%M:%SZ") if date_column == "datetime" else dates.dt.strftime("%Y-%m-%d")

    value_columns = [column for column in spec["required"] if column != date_column]
    for column in value_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"العمود {column} يحتوي على قيم غير رقمية أو فارغة.")
    if dataset_id == "XAU_USD":
        if (frame[["open", "high", "low", "close"]] <= 0).any().any():
            raise ValueError("أسعار XAU/USD يجب أن تكون موجبة.")
        if (frame["high"] < frame[["open", "low", "close"]].max(axis=1)).any():
            raise ValueError("قيمة high أقل من أحد أسعار الشمعة.")
        if (frame["low"] > frame[["open", "high", "close"]].min(axis=1)).any():
            raise ValueError("قيمة low أعلى من أحد أسعار الشمعة.")
    frame = frame.sort_values(date_column, kind="stable").reset_index(drop=True)
    metadata = {
        "dataset_id": dataset_id,
        "rows": int(len(frame)),
        "first_observation": str(frame[date_column].iloc[0]),
        "last_observation": str(frame[date_column].iloc[-1]),
        "date_column": date_column,
        "source_class": "USER_PROVIDED",
        "independently_verified": False,
    }
    return frame, metadata


def save_manual_csv(dataset_id: str, content: bytes | str, root: str | Path) -> dict[str, Any]:
    frame, metadata = validate_manual_csv(dataset_id, content)
    spec = DATASET_SPECS[dataset_id]
    directory = input_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    csv_text = frame.to_csv(index=False, lineterminator="\n")
    csv_path = directory / spec["filename"]
    csv_path.write_text(csv_text, encoding="utf-8")
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest = {
        "manifest_version": 1,
        "series_id": dataset_id,
        "source": "USER_PROVIDED",
        "source_class": "USER_PROVIDED",
        "source_filename": spec["filename"],
        "sha256": digest,
        "row_count": metadata["rows"],
        "date_column": metadata["date_column"],
        "first_observation_date": metadata["first_observation"],
        "last_observation_date": metadata["last_observation"],
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "verified_at_utc": None,
        "independently_verified": False,
        "validation": {
            "status": "PASS",
            "method": "schema, timestamp, numeric, uniqueness, and basic OHLC checks",
            "scope": "structural_only_not_source_authenticity",
        },
    }
    csv_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {**metadata, "sha256": digest, "file": str(csv_path)}


def user_manifest(dataset_id: str, root: str | Path) -> dict[str, Any] | None:
    spec = DATASET_SPECS.get(dataset_id)
    if not spec:
        return None
    manifest_path = input_dir(root) / Path(spec["filename"]).with_suffix(".manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if manifest.get("source_class") != "USER_PROVIDED":
        return None
    return manifest
