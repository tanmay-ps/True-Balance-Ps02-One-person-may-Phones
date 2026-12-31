#!/usr/bin/env python3
"""Standalone schema & format adapter from ``applications2.csv`` to PS-02 11-column CSV.

Does not modify ``detector/``, ``detector/artifacts/``, or ``run.py``.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

# Canonical PS-02 11-column order.
PS02_COLUMNS: tuple[str, ...] = (
    "application_id",
    "ts",
    "name",
    "dob",
    "pin_code",
    "device_id",
    "sim_hash",
    "payout_account_hash",
    "ifsc",
    "amount",
    "channel",
)

# Source column -> canonical PS-02 column.
# All 11 columns in applications2.csv already match canonical PS-02 names.
COL_MAP: dict[str, str] = {
    "application_id": "application_id",
    "ts": "ts",
    "name": "name",
    "dob": "dob",
    "pin_code": "pin_code",
    "device_id": "device_id",
    "sim_hash": "sim_hash",
    "payout_account_hash": "payout_account_hash",
    "ifsc": "ifsc",
    "amount": "amount",
    "channel": "channel",
}

NULL_TOKENS: frozenset[str] = frozenset({"", "null", "none", "nan", "na", "n/a"})
_RE_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_DMY_DASH = re.compile(r"^\d{2}-\d{2}-\d{4}$")
_RE_DMY_SLASH = re.compile(r"^\d{2}/\d{2}/\d{4}$")
_RE_YMD_SLASH = re.compile(r"^\d{4}/\d{2}/\d{2}$")


def clean_str(value: Any) -> str:
    """Trim whitespace and normalize null-like tokens to empty string."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in NULL_TOKENS:
        return ""
    return text


def parse_ts(raw: str) -> str:
    """Parse timestamp string into ISO ``YYYY-MM-DDTHH:MM:SS`` or ``""``."""
    text = clean_str(raw)
    if not text:
        return ""
    # Fast path for ISO-8601 (including optional Z / offset).
    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt.strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        pass

    for fmt in (
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%YT%H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%Y-%m-%d %H:%M",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y",
        "%Y-%m-%d",
        "%d/%m/%Y",
    ):
        try:
            dt = datetime.strptime(text, fmt)
            return dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue
    return ""


def parse_dob(raw: str) -> str:
    """Parse DOB string into ISO ``YYYY-MM-DD`` or ``""`` (never fabricates YYYY-01-01)."""
    text = clean_str(raw)
    if not text:
        return ""
    # Strip trailing time part if present (e.g. '1990-05-12T00:00:00' or '22-09-1968 00:00:00').
    date_part = text.split("T", 1)[0].split(" ", 1)[0].strip()

    if _RE_ISO_DATE.match(date_part):
        try:
            return datetime.strptime(date_part, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            return ""
    if _RE_DMY_DASH.match(date_part):
        try:
            return datetime.strptime(date_part, "%d-%m-%Y").strftime("%Y-%m-%d")
        except ValueError:
            return ""
    if _RE_DMY_SLASH.match(date_part):
        try:
            return datetime.strptime(date_part, "%d/%m/%Y").strftime("%Y-%m-%d")
        except ValueError:
            return ""
    if _RE_YMD_SLASH.match(date_part):
        try:
            return datetime.strptime(date_part, "%Y/%m/%d").strftime("%Y-%m-%d")
        except ValueError:
            return ""
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%m-%d-%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(date_part, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def parse_amount(raw: str) -> tuple[str, bool]:
    """Parse numeric amount; coerce invalid/missing values to ``0.0``."""
    text = clean_str(raw).replace(",", "")
    if not text:
        return "0.0", True
    try:
        val = float(text)
    except ValueError:
        return "0.0", True
    if not math.isfinite(val):
        return "0.0", True
    if val.is_integer():
        return str(int(val)), False
    return f"{val:.2f}".rstrip("0").rstrip("."), False


def adapt(input_path: Path, output_path: Path) -> None:
    inverse_map = {target: src for src, target in COL_MAP.items()}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    empty_counts: dict[str, int] = {col: 0 for col in PS02_COLUMNS}
    amount_coerced = 0
    ts_parse_failed = 0
    dob_parse_failed = 0
    generated_ids = 0
    duplicate_ids_fixed = 0
    seen_ids: set[str] = set()
    seq_counter = 1
    row_count = 0

    with input_path.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        src_fields = reader.fieldnames or []
        missing_src_cols = [src for src in COL_MAP if src not in src_fields]
        extra_src_cols = [c for c in src_fields if c not in COL_MAP]

        with output_path.open("w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=PS02_COLUMNS)
            writer.writeheader()

            for row in reader:
                row_count += 1

                def get(target_col: str) -> str:
                    src_col = inverse_map.get(target_col)
                    if src_col is None or src_col not in row:
                        return ""
                    return clean_str(row[src_col])

                raw_id = get("application_id")
                if not raw_id or raw_id in seen_ids:
                    if raw_id in seen_ids:
                        duplicate_ids_fixed += 1
                    else:
                        generated_ids += 1
                    while True:
                        candidate = f"A{seq_counter:06d}"
                        seq_counter += 1
                        if candidate not in seen_ids:
                            app_id = candidate
                            break
                else:
                    app_id = raw_id
                seen_ids.add(app_id)

                raw_ts = get("ts")
                ts_val = parse_ts(raw_ts)
                if raw_ts and not ts_val:
                    ts_parse_failed += 1

                raw_dob = get("dob")
                dob_val = parse_dob(raw_dob)
                if raw_dob and not dob_val:
                    dob_parse_failed += 1

                amt_val, coerced = parse_amount(get("amount"))
                if coerced:
                    amount_coerced += 1

                out_row = {
                    "application_id": app_id,
                    "ts": ts_val,
                    "name": get("name"),
                    "dob": dob_val,
                    "pin_code": get("pin_code"),
                    "device_id": get("device_id"),
                    "sim_hash": get("sim_hash"),
                    "payout_account_hash": get("payout_account_hash"),
                    "ifsc": get("ifsc").upper(),
                    "amount": amt_val,
                    "channel": get("channel").lower(),
                }

                for col in PS02_COLUMNS:
                    if out_row[col] == "":
                        empty_counts[col] += 1

                writer.writerow(out_row)

    print("Source file:", input_path)
    print("Output file:", output_path)
    print("Source columns count:", len(src_fields))
    print("Missing mapped source columns:", missing_src_cols)
    print("Unused extra source columns:", extra_src_cols)
    print("COL_MAP:")
    print(json.dumps(COL_MAP, indent=2))
    print(f"Total rows written: {row_count}")
    print(f"Generated application_ids: {generated_ids}")
    print(f"Duplicate application_ids renamed: {duplicate_ids_fixed}")
    print(f"Unparseable non-empty ts values: {ts_parse_failed}")
    print(f"Unparseable non-empty dob values: {dob_parse_failed}")
    print(f"Amount values coerced to 0.0: {amount_coerced}")
    print("Empty/null counts per canonical column:")
    for col in PS02_COLUMNS:
        print(f"  {col}: {empty_counts[col]}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    adapt(root / "applications2.csv", root / "data" / "applications2_ps02.csv")


if __name__ == "__main__":
    main()
