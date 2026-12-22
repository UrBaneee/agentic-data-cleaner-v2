# mcp_server/tools/coerce_types.py
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List
from pathlib import Path
import pandas as pd

from ._utils import version_path, ensure_dirs, read_raw, typed_view, write_csv
from .generate_diff import run as diff_run
from .number_text import convert_column, mostly_numbers
from .param_contracts import validate_params

logger = logging.getLogger(__name__)

# Column-name keywords that indicate an identifier / formatted code.
# Even if a planner passes these in numeric_columns we refuse to coerce them
# because the conversion would silently destroy leading zeros or separators.
_IDENTIFIER_NAME_KEYWORDS = frozenset({
    "zip", "postal", "postcode", "post_code",
    "phone", "mobile", "cell", "fax", "tel", "telephone",
    "ssn", "sin", "ein", "tin", "vat",
    "iban", "bic", "swift", "routing",
    "barcode", "isbn", "upc", "ean",
    "imei", "serial",
    "account_no", "account_num", "acct_no", "acct_num",
    "npi", "ndc",
})


def _is_identifier_column(col_name: str, series: pd.Series) -> bool:
    """
    Return True if this column looks like a formatted identifier code.

    Checks:
      1. Column name contains a known identifier keyword.
      2. More than 10% of non-null values have leading zeros (zero-padded codes).
    """
    name_lower = col_name.lower()
    if any(kw in name_lower for kw in _IDENTIFIER_NAME_KEYWORDS):
        return True

    # Leading-zero content check
    str_vals = series.dropna().astype(str).head(50)
    if len(str_vals) == 0:
        return False
    leading_zero_frac = float(
        str_vals.apply(lambda v: bool(v.startswith("0") and re.match(r"^\d+$", v.strip())))
        .mean()
    )
    return leading_zero_frac > 0.1

def _failures(original: pd.Series, converted: pd.Series, reason: str) -> Dict[str, Any]:
    """Which values could not be converted; they are left as they were."""
    failed = original[original.notna() & converted.isna()]
    if failed.empty:
        return {}
    return {"failed_reason": reason,
            "failed_examples": [str(v) for v in failed.unique()[:5]]}


"""
Tool: coerce_types

Coerces object/string columns to their correct numeric or date types.

Params (all optional):
  numeric_columns: list[str]  — columns to coerce via pd.to_numeric (failures keep their text)
  date_columns:    list[str]  — columns to coerce via pd.to_datetime, stored as ISO date strings
  skip_columns:    list[str]  — columns to leave untouched (takes priority)

The planner passes numeric_columns and date_columns based on profiling signals
(looks_numeric=True / looks_date=True). If both lists are empty, the tool is a no-op.

Per-column stats returned:
  {column, from_dtype, to_dtype, coerced_count, failed_count}
"""


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("coerce_types", params)
    d = ensure_dirs(run_dir)
    raw = read_raw(dataset_path)
    df = typed_view(raw)

    numeric_columns: List[str] = list(params.get("numeric_columns", []))
    date_columns: List[str] = list(params.get("date_columns", []))
    skip_columns: set = set(params.get("skip_columns", []))

    columns_coerced = []

    # --- Coerce numeric columns ---
    for col in numeric_columns:
        if col not in df.columns:
            continue
        if col in skip_columns:
            continue

        # Safety guard: refuse to coerce identifier / formatted-code columns even
        # if the planner asked for it.  Coercing a zip-code column like "01234"
        # to float64 would silently produce 1234.0 — leading zeros destroyed.
        if _is_identifier_column(col, df[col]):
            logger.warning(
                "coerce_types: skipping column %r — detected as identifier/code "
                "(leading zeros or known keyword). Add to skip_columns to suppress.",
                col,
            )
            continue

        from_dtype = str(df[col].dtype)
        original = df[col].copy()

        # Set by the executor under `constraints`: write amounts given as text
        # as numbers, blank the placeholders, and leave what could mean two things.
        if params.get("text_numbers") and mostly_numbers(raw[col]):
            before = raw[col]
            found = convert_column(before.tolist())
            converted = before.map(found["converted"])
            blanked = before.isin(found["blanked"])
            raw[col] = converted.where(converted.notna(), before.mask(blanked, ""))
            columns_coerced.append({
                "column": col,
                "converted_count": int(converted.notna().sum()),
                "blanked_count": int(blanked.sum()),
                "unresolved_count": int(before.isin(found["unresolved"]).sum()),
                "unresolved_examples": [str(v) for v in found["unresolved"][:5]],
            })
            continue

        # A value that parses is already written as a number; one that does
        # not keeps its original text. Nothing in the data is rewritten.
        coerced = pd.to_numeric(df[col], errors="coerce")

        non_null_before = original.notna().sum()
        non_null_after = coerced.notna().sum()
        # Values that were non-null before but became NaN after = failed coercions
        failed_count = int(non_null_before - non_null_after)
        # Values that were non-null before AND are non-null after = successfully coerced
        coerced_count = int(non_null_after)

        to_dtype = str(coerced.dtype)

        columns_coerced.append({
            "column": col,
            "from_dtype": from_dtype,
            "to_dtype": to_dtype,
            "coerced_count": coerced_count,
            "failed_count": failed_count,
            **_failures(original, coerced, "not a plain number"),
        })

    # --- Coerce date columns ---
    for col in date_columns:
        if col not in df.columns:
            continue
        if col in skip_columns:
            continue

        from_dtype = str(df[col].dtype)
        original = df[col].copy()

        # Element-wise parsing so mixed formats (ISO, DD/MM/YYYY, long-form) all parse.
        # pandas 2.x vectorised pd.to_datetime silently drops values whose format
        # differs from the majority format inferred from the whole column.
        parsed = df[col].apply(lambda v: pd.to_datetime(v, errors="coerce") if pd.notna(v) else pd.NaT)
        # Store as ISO date strings; a failed parse keeps its original text
        ok = parsed.notna()
        raw.loc[ok, col] = [v.strftime("%Y-%m-%d") for v in parsed[ok]]

        non_null_before = original.notna().sum()
        non_null_after = parsed.notna().sum()
        failed_count = int(non_null_before - non_null_after)
        coerced_count = int(non_null_after)

        to_dtype = "object (ISO date string)"

        columns_coerced.append({
            "column": col,
            "from_dtype": from_dtype,
            "to_dtype": to_dtype,
            "coerced_count": coerced_count,
            "failed_count": failed_count,
            **_failures(original, parsed, "not a recognised date"),
        })

    # --- Write output ---
    out_path = version_path(d, dataset_path, "coerce_types", params)
    output_dataset_path = write_csv(raw, out_path)

    diff = diff_run(dataset_path, output_dataset_path, params={}, run_dir=run_dir)

    return {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
        "change_summary": {
            "columns_coerced": columns_coerced,
        },
    }
