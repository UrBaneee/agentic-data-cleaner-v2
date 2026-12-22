# mcp_server/tools/handle_missing.py
from __future__ import annotations
from typing import Any, Dict
from pathlib import Path
import pandas as pd

from ._utils import (version_path, ensure_dirs, read_raw, typed_view, numeric_values,
                     has_decimals, cell_text, write_csv)
from .generate_diff import run as diff_run
from .param_contracts import validate_params

try:
    from sklearn.impute import KNNImputer
except ImportError:
    KNNImputer = None

"""
Tool: handle_missing

Params-driven missing value imputation with selective column skipping.

Params (all optional — empty params = backward-compatible blanket fill):
  strategy:       {"numeric": "median"|"mean"|"zero"|"knn",
                   "categorical": "mode"|"empty"|"encode_missing"}
  skip_columns:   list of column names to leave untouched
  null_threshold:  float 0-1; columns with null_ratio above this are auto-skipped
                   (default 1.0 = disabled)
  knn_neighbors:  int; number of neighbors for KNN imputation (default 5,
                  only used when strategy.numeric = "knn")

Never removes rows: use `deduplicate` for that.
"""


def _infer_decimals(series: pd.Series) -> int:
    """Infer the maximum number of decimal places used in a numeric series."""
    decimals = 0
    for val in series.dropna():
        s = str(val)
        if "." in s:
            decimals = max(decimals, len(s.rstrip("0").split(".")[-1]))
    return decimals


def _fill_numeric(series: pd.Series, strategy: str) -> pd.Series:
    if strategy == "mean":
        return series.fillna(series.mean())
    if strategy == "zero":
        return series.fillna(0)
    # default: median
    return series.fillna(series.median())


def _fill_categorical(series: pd.Series, strategy: str) -> pd.Series:
    if strategy == "empty":
        return series.fillna("")
    if strategy == "encode_missing":
        return series.fillna("__MISSING__")
    # default: mode
    mode = series.mode(dropna=True)
    fill = mode.iloc[0] if not mode.empty else ""
    return series.fillna(fill)


def _apply_knn_imputation(
    df: pd.DataFrame,
    numeric_cols: list,
    n_neighbors: int,
) -> tuple[pd.DataFrame, bool]:
    """
    Apply KNN imputation to the given numeric columns in df.
    Returns (updated_df, used_fallback).
    If sklearn is unavailable, falls back to median per column.
    """
    if KNNImputer is None:
        # Fallback: median imputation
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
        return df, True

    # Capture decimal precision before imputation
    decimals_map = {col: _infer_decimals(df[col]) for col in numeric_cols}

    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

    # Round to original precision
    for col in numeric_cols:
        dec = decimals_map[col]
        if dec > 0:
            df[col] = df[col].round(dec)

    return df, False


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("handle_missing", params)
    d = ensure_dirs(run_dir)
    raw = read_raw(dataset_path)
    view = typed_view(raw)
    # Work copy: numeric-looking columns become numbers for the statistics.
    df = view.copy()
    for col in df.columns:
        values = numeric_values(view[col])
        if values is not None:
            df[col] = values

    rows_before = len(df)

    # --- Parse params (backward-compatible defaults) ---
    strategy = params.get("strategy", {})
    if not isinstance(strategy, dict):
        strategy = {}
    numeric_strat = strategy.get("numeric", "median")
    categorical_strat = strategy.get("categorical", "mode")

    skip_columns = set(params.get("skip_columns", []))
    null_threshold = float(params.get("null_threshold", 1.0))
    knn_neighbors = int(params.get("knn_neighbors", 5))
    # Columns whose unique_ratio exceeds this are treated as identifiers and
    # skipped for mode imputation (e.g. Email, ID columns).
    id_unique_threshold = float(params.get("id_unique_threshold", 0.7))
    # Mode dominance threshold: only mode-impute a categorical column if the
    # mode value appears in at least this fraction of non-null values.
    # 0.0 = disabled (always fill, backward-compat default).
    # Recommended: 0.3 — avoids fabricating data when no clear majority exists.
    mode_dominance_threshold = float(params.get("mode_dominance_threshold", 0.0))

    skipped_cols = []

    # --- KNN path: collect eligible numeric columns, then impute all at once ---
    if numeric_strat == "knn":
        knn_numeric_cols = []
        result_extra = {}

        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue

            # Explicit skip
            if col in skip_columns:
                if df[col].isna().any():
                    skipped_cols.append({"column": col, "reason": "skip_columns"})
                continue

            # Auto-skip by null_threshold
            if df[col].isna().any():
                col_null_ratio = float(df[col].isna().mean())
                if col_null_ratio > null_threshold:
                    skipped_cols.append({
                        "column": col,
                        "reason": f"null_ratio {col_null_ratio:.3f} > threshold {null_threshold}",
                    })
                    continue

            if df[col].isna().any():
                knn_numeric_cols.append(col)

        if knn_numeric_cols:
            df, used_fallback = _apply_knn_imputation(df, knn_numeric_cols, knn_neighbors)
            if used_fallback:
                result_extra["knn_fallback"] = "sklearn not installed, used median"

        # Handle categorical columns normally
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                continue
            if not df[col].isna().any():
                continue
            if col in skip_columns:
                if col not in [s["column"] for s in skipped_cols]:
                    skipped_cols.append({"column": col, "reason": "skip_columns"})
                continue
            col_null_ratio = float(df[col].isna().mean())
            if col_null_ratio > null_threshold:
                if col not in [s["column"] for s in skipped_cols]:
                    skipped_cols.append({
                        "column": col,
                        "reason": f"null_ratio {col_null_ratio:.3f} > threshold {null_threshold}",
                    })
                continue
            # Skip high-cardinality columns: mode imputation on identifiers
            # (e.g. Email) creates duplicates and is semantically wrong.
            col_nunique = int(df[col].nunique(dropna=True))
            col_unique_ratio = col_nunique / max(len(df), 1)
            if col_unique_ratio > id_unique_threshold:
                skipped_cols.append({
                    "column": col,
                    "reason": f"high-cardinality (unique_ratio={col_unique_ratio:.2f}>{id_unique_threshold}); skipped to avoid identifier corruption",
                })
                continue
            # Mode dominance gate: skip if no clear majority value.
            if mode_dominance_threshold > 0.0 and categorical_strat == "mode":
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    mode_freq = float(non_null.value_counts(normalize=True).iloc[0])
                    if mode_freq < mode_dominance_threshold:
                        skipped_cols.append({
                            "column": col,
                            "reason": (
                                f"mode not dominant enough "
                                f"(top_freq={mode_freq:.2f}<{mode_dominance_threshold}); "
                                "filling would fabricate minority-class data"
                            ),
                        })
                        continue
            df[col] = _fill_categorical(df[col], categorical_strat)

    else:
        result_extra = {}

        for col in df.columns:
            if not df[col].isna().any():
                continue

            # 1. Explicit skip
            if col in skip_columns:
                skipped_cols.append({"column": col, "reason": "skip_columns"})
                continue

            # 2. Auto-skip by null_threshold
            col_null_ratio = float(df[col].isna().mean())
            if col_null_ratio > null_threshold:
                skipped_cols.append({
                    "column": col,
                    "reason": f"null_ratio {col_null_ratio:.3f} > threshold {null_threshold}",
                })
                continue

            # 3. Fill
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = _fill_numeric(df[col], numeric_strat)
            else:
                # Skip high-cardinality categorical columns (identifiers like Email)
                col_nunique = int(df[col].nunique(dropna=True))
                col_unique_ratio = col_nunique / max(len(df), 1)
                if col_unique_ratio > id_unique_threshold:
                    skipped_cols.append({
                        "column": col,
                        "reason": f"high-cardinality (unique_ratio={col_unique_ratio:.2f}>{id_unique_threshold}); skipped to avoid identifier corruption",
                    })
                else:
                    # Mode dominance gate
                    _skipped_by_dominance = False
                    if mode_dominance_threshold > 0.0 and categorical_strat == "mode":
                        non_null = df[col].dropna()
                        if len(non_null) > 0:
                            mode_freq = float(non_null.value_counts(normalize=True).iloc[0])
                            if mode_freq < mode_dominance_threshold:
                                skipped_cols.append({
                                    "column": col,
                                    "reason": (
                                        f"mode not dominant enough "
                                        f"(top_freq={mode_freq:.2f}<{mode_dominance_threshold}); "
                                        "filling would fabricate minority-class data"
                                    ),
                                })
                                _skipped_by_dominance = True
                    if not _skipped_by_dominance:
                        df[col] = _fill_categorical(df[col], categorical_strat)

    # Filling only: this tool never removes rows. Removing duplicates, including
    # ones that filling creates, is the `deduplicate` step's job.
    # Write back only the cells that were missing and are now filled.
    for col in raw.columns:
        filled = view[col].isna() & df[col].notna()
        if filled.any():
            decimals = has_decimals(raw[col])
            raw.loc[filled, col] = [cell_text(v, decimals) for v in df.loc[filled, col]]

    # Values worked out from a unit-price rule (constraints only): blank cells
    # named by the executor.
    for col, cells in params.get("rule_fills", {}).items():
        for row, text in cells.items():
            raw.at[int(row), col] = text

    out_path = version_path(d, dataset_path, "handle_missing", params)
    output_dataset_path = write_csv(raw, out_path)

    diff = diff_run(dataset_path, output_dataset_path,
                    params={"before_row_positions": list(range(rows_before))},
                    run_dir=run_dir)

    result = {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
        "rows_before": rows_before,
        "rows_after": len(df),
        "skipped_columns": skipped_cols,
    }
    result.update(result_extra)
    return result
