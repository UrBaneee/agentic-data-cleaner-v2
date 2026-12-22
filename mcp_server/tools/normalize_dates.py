# mcp_server/tools/normalize_dates.py
from __future__ import annotations

import re
from typing import Any, Dict, List
from pathlib import Path
import pandas as pd

from ._utils import version_path, ensure_dirs, read_raw, typed_view, write_csv
from .generate_diff import run as diff_run
from .param_contracts import validate_params

"""
Tool: normalize_dates

Standardizes date column formats to ISO 8601 (YYYY-MM-DD by default).

Params (all optional):
  date_columns:    list[str]  — columns to normalize (required to do any work)
  output_format:   str        — strftime format string for output (default: "%Y-%m-%d")

If date_columns is empty or not provided, the tool is a no-op (writes output unchanged
and still generates a diff showing no changes).

Per-column stats returned:
  {column, values_parsed, values_failed, format_used, dayfirst,
   failed_examples, ambiguous_day_month}
"""


def _is_ambiguous(value: Any) -> bool:
    """True for a numeric date whose day and month could be swapped."""
    m = re.match(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}", str(value))
    if not m:
        return False
    first, second = int(m.group(1)), int(m.group(2))
    return first <= 12 and second <= 12 and first != second


def parse_date(value: Any, dayfirst: bool) -> Any:
    """One cell as a timestamp, or NaT."""
    if pd.isna(value):
        return pd.NaT
    # A year-first date (2022-06-01) is never day-first
    return pd.to_datetime(
        value, dayfirst=dayfirst and not re.match(r"^\s*\d{4}", str(value)), errors="coerce")


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("normalize_dates", params)
    d = ensure_dirs(run_dir)
    raw = read_raw(dataset_path)
    df = typed_view(raw)

    date_columns: List[str] = list(params.get("date_columns", []))
    output_format: str = params.get("output_format", "%Y-%m-%d")
    # dayfirst_columns: set of column names where dates begin with DD (day-first)
    # e.g. "15/03/2024" rather than "03/15/2024".  When set, pandas parses with
    # dayfirst=True so ambiguous dates like "01/02/2024" become Feb 1, not Jan 2.
    # The profiler auto-detects this via _detect_dayfirst() heuristic.
    dayfirst_columns: set = set(params.get("dayfirst_columns", []))

    columns_normalized = []

    for col in date_columns:
        if col not in df.columns:
            continue

        original = df[col].copy()
        dayfirst = col in dayfirst_columns

        # pandas 2.x vectorised pd.to_datetime silently returns NaT for values
        # whose format differs from the majority in the column.  Element-wise
        # parsing handles each value independently and is essential for columns
        # that contain a mix of date formats (e.g. ISO + DD/MM/YYYY + long-form).
        # dayfirst kwarg controls how ambiguous dates like "01/02/2024" are parsed.
        parsed = df[col].apply(lambda v: parse_date(v, dayfirst))
        # Format successfully-parsed values; a failed parse keeps its text
        ok = parsed.notna()
        raw.loc[ok, col] = [v.strftime(output_format) for v in parsed[ok]]

        non_null_before = int(original.notna().sum())
        non_null_after = int(parsed.notna().sum())
        values_parsed = non_null_after
        values_failed = int(non_null_before - non_null_after)

        columns_normalized.append({
            "column": col,
            "values_parsed": values_parsed,
            "values_failed": values_failed,
            "format_used": output_format,
            "dayfirst": dayfirst,
            "failed_examples": [str(v) for v in original[original.notna() & ~ok].unique()[:5]],
            "ambiguous_day_month": int(sum(_is_ambiguous(v) for v in original.dropna())),
        })

    # Write output dataset (even for no-op)
    out_path = version_path(d, dataset_path, "normalize_dates", params)
    output_dataset_path = write_csv(raw, out_path)

    diff = diff_run(dataset_path, output_dataset_path, params={}, run_dir=run_dir)

    return {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
        "change_summary": {
            "columns_normalized": columns_normalized,
            "output_format": output_format,
        },
    }
