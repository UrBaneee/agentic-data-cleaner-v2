# mcp_server/tools/clean_strings.py
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List
from pathlib import Path

import numpy as np
import pandas as pd

from ._utils import AMBIGUOUS_NULLS, ensure_dirs, read_raw, typed_view, write_csv
from .generate_diff import run as diff_run
from .param_contracts import validate_params

"""
Tool: clean_strings

Applies a configurable set of string-cleaning operations to all object-dtype
columns (or a user-specified subset).

Params (all optional):
  columns:    list[str]  — columns to clean; default = all object-dtype columns
  operations: list[str]  — operations to apply; default = all four below
                           ["trim", "collapse_whitespace",
                            "strip_nonprintable", "normalize_empty"]
  case:       str        — "lower" | "upper" | "title"  (not applied by default)

Returns:
  output_dataset_path  — path to cleaned CSV
  diff_path            — path to diff JSON
  change_summary       — per-column dict:
      {col: {trimmed, whitespace_collapsed, nonprintable_stripped,
             empty_normalized, total_cells_changed}}
"""

# Pseudo-null values to replace with real NaN (matched case-insensitively after trim)
_PSEUDO_NULLS: frozenset[str] = frozenset({
    "n/a", "na", "null", "none", "nan", "-", ".", "--",
    "missing", "undefined", "#n/a", "#ref!", "#value!", "",
})

# Regex: one or more internal whitespace chars (space / tab / other horizontal ws)
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")

# Regex: characters to strip as "non-printable"
#   - Zero-width / invisible Unicode (U+200B..U+200D, U+FEFF, U+2060, etc.)
#   - ASCII control chars (0x00–0x1F) EXCEPT newline (0x0A) and CR (0x0D)
_NONPRINTABLE_RE = re.compile(
    r"[\u200b-\u200d\u2028\u2029\u202a-\u202e\u2060-\u2064\ufeff"
    r"\x00-\x09\x0b\x0c\x0e-\x1f\x7f]"
)


# ---------------------------------------------------------------------------
# Per-series helpers — each returns (new_series, count_changed)
# ---------------------------------------------------------------------------

def _apply_trim(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip leading/trailing whitespace."""
    mask = series.notna()
    stripped = series.copy()
    stripped[mask] = series[mask].str.strip()
    changed = int((stripped != series).sum())
    return stripped, changed


def _apply_collapse_whitespace(series: pd.Series) -> tuple[pd.Series, int]:
    """Replace runs of internal whitespace with a single space."""
    mask = series.notna()
    collapsed = series.copy()

    def _collapse(s: str) -> str:
        return _MULTI_SPACE_RE.sub(" ", s)

    collapsed[mask] = series[mask].apply(_collapse)
    changed = int((collapsed != series).sum())
    return collapsed, changed


def _apply_strip_nonprintable(series: pd.Series) -> tuple[pd.Series, int]:
    """Remove zero-width spaces, invisible Unicode, and ASCII control chars."""
    mask = series.notna()
    cleaned = series.copy()

    def _strip(s: str) -> str:
        return _NONPRINTABLE_RE.sub("", s)

    cleaned[mask] = series[mask].apply(_strip)
    changed = int((cleaned != series).sum())
    return cleaned, changed


def _apply_normalize_empty(
    series: pd.Series, keep: frozenset = frozenset()
) -> tuple[pd.Series, int]:
    """Convert pseudo-null strings to real np.nan."""
    mask = series.notna()
    normalized = series.copy()

    def _to_nan(s: str):
        # After trim (should already be done), check against pseudo-null set
        if s.strip() not in keep and s.strip().lower() in _PSEUDO_NULLS:
            return np.nan
        return s

    normalized[mask] = series[mask].apply(_to_nan)
    # Count cells that went from non-null to null
    changed = int(mask.sum() - normalized.notna().sum())
    return normalized, changed


def _apply_case(series: pd.Series, case: str) -> pd.Series:
    """Normalize case for non-null string values."""
    mask = series.notna()
    result = series.copy()
    if case == "lower":
        result[mask] = series[mask].str.lower()
    elif case == "upper":
        result[mask] = series[mask].str.upper()
    elif case == "title":
        result[mask] = series[mask].str.title()
    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def default_columns(df: pd.DataFrame) -> List[str]:
    """Columns holding anything that is not a number (blanks and tokens count)."""
    return [c for c in df.columns
            if df.empty or pd.to_numeric(df[c], errors="coerce").isna().any()]


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("clean_strings", params)
    d = ensure_dirs(run_dir)
    # Raw text, so pseudo-null strings arrive as values this tool can normalise.
    df = read_raw(dataset_path)
    view = typed_view(df)
    numeric = {c for c in df.columns if pd.api.types.is_numeric_dtype(view[c])}

    # --- Determine columns to operate on ---
    explicit_columns: List[str] | None = params.get("columns")
    if explicit_columns:
        target_cols = [c for c in explicit_columns if c in df.columns]
    else:
        target_cols = default_columns(df)

    # --- Determine operations ---
    default_ops = ["trim", "collapse_whitespace", "strip_nonprintable", "normalize_empty"]
    operations: List[str] = params.get("operations", default_ops)
    op_set = set(operations)

    # --- Optional case normalization ---
    case: str | None = params.get("case")

    # --- Apply operations column by column ---
    change_summary: Dict[str, Dict[str, int]] = {}

    for col in target_cols:
        series = df[col].copy()
        col_stats: Dict[str, int] = {
            "trimmed": 0,
            "whitespace_collapsed": 0,
            "nonprintable_stripped": 0,
            "empty_normalized": 0,
            "total_cells_changed": 0,
        }

        # Track which cells were changed overall (union of all ops)
        original = df[col].copy()

        if "trim" in op_set:
            series, n = _apply_trim(series)
            col_stats["trimmed"] = n

        if "collapse_whitespace" in op_set:
            series, n = _apply_collapse_whitespace(series)
            col_stats["whitespace_collapsed"] = n

        if "strip_nonprintable" in op_set:
            series, n = _apply_strip_nonprintable(series)
            col_stats["nonprintable_stripped"] = n

        if "normalize_empty" in op_set:
            series, n = _apply_normalize_empty(
                series, frozenset() if col in numeric else AMBIGUOUS_NULLS)
            col_stats["empty_normalized"] = n

        if case:
            series = _apply_case(series, case)

        df[col] = series

        # total_cells_changed: cells that differ from original (NaN→NaN counts as unchanged)
        orig_na = original.isna()
        new_na = series.isna()
        # Cells changed: (was non-null AND now different value) OR (was non-null AND now null)
        value_changed = (~orig_na & ~new_na & (original.astype(str) != series.astype(str)))
        became_null = (~orig_na & new_na)
        col_stats["total_cells_changed"] = int((value_changed | became_null).sum())

        change_summary[col] = col_stats

    # Abbreviation normalization: uppercase short (≤ 3-char) lowercase values in
    # columns that mix Title-Case long values with lowercase abbreviations.
    # E.g. "hr" → "HR" when the column also contains "Engineering", "Finance".
    abbreviation_columns = params.get("abbreviation_columns", [])
    abbreviation_changes: dict = {}
    for col in abbreviation_columns:
        if col not in df.columns or df[col].dtype != "object":
            continue
        replace_map: dict = {}
        for val in df[col].dropna().astype(str).unique():
            stripped = val.strip()
            if stripped.islower() and stripped.isalpha() and len(stripped) <= 3:
                upper = stripped.upper()
                if upper != val:
                    replace_map[val] = upper
        if replace_map:
            before = df[col].copy()
            df[col] = df[col].map(
                lambda v: replace_map.get(str(v), v) if pd.notna(v) else v
            )
            changed = int(
                (df[col].fillna("__NULL__") != before.fillna("__NULL__")).sum()
            )
            abbreviation_changes[col] = {
                "values_normalized": changed,
                "replacements": replace_map,
            }

    # Per-column case normalization (most-frequent-variant)
    case_columns = params.get("case_columns", [])
    case_changes = {}
    for col in case_columns:
        if col not in df.columns or df[col].dtype != "object":
            continue
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        # Group unique values by their lowercase form
        lower_groups: dict = {}
        for v in s.unique():
            lower_groups.setdefault(v.lower(), []).append(v)
        # Build replacement map: non-canonical → canonical (most frequent variant)
        replace_map = {}
        for variants in lower_groups.values():
            if len(variants) <= 1:
                continue
            # Pick variant that appears most often in the column
            counts = s.value_counts()
            canonical = max(variants, key=lambda v: counts.get(v, 0))
            for v in variants:
                if v != canonical:
                    replace_map[v] = canonical
        if replace_map:
            before_vals = df[col].copy()
            df[col] = df[col].map(lambda v: replace_map.get(str(v), v) if pd.notna(v) else v)
            changed = int((df[col] != before_vals).sum())
            case_changes[col] = {"canonical_forms_used": len(set(replace_map.values())), "values_normalized": changed}

    # --- Write output ---
    out_path = Path(d["data_versions"]) / (Path(dataset_path).stem + "__clean_strings.csv")
    output_dataset_path = write_csv(df, out_path)

    diff = diff_run(dataset_path, output_dataset_path, params={}, run_dir=run_dir)

    return {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
        "change_summary": change_summary,
        "case_changes": case_changes,
        "abbreviation_changes": abbreviation_changes,
    }
