# mcp_server/tools/handle_outliers.py
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List

import json
import pandas as pd

from ._utils import version_path, read_raw, typed_view, numeric_values, has_decimals, cell_text, write_csv
from .generate_diff import run as diff_run
from .param_contracts import IQR_MULTIPLIER_MIN, validate_params

"""
Tool: handle_outliers

What this tool does (as implemented):
- Reads the input CSV into a DataFrame.
- Handles outliers in numeric columns based on params.method and params.action:

  methods:
  - "quantile_clip": bounds are the [lower_q, upper_q] quantiles
  - "iqr" (default): bounds are [Q1 - k*IQR, Q3 + k*IQR], k = iqr_multiplier (>= 1.5)
  - "zscore": flag/clip values where abs(z) > z_threshold (default 3.0)

  actions:
  - "clip" (default): clip values to computed bounds
  - "flag": add a boolean {col}_is_outlier column per affected numeric column WITHOUT modifying values
  - "remove": drop rows where any value exceeds bounds

- Writes a new dataset version to:
  {run_dir}/data_versions/{dataset_stem}__handle_outliers.csv
- Writes a diff JSON (operation-level summary) to:
  {run_dir}/diffs/{output_stem}.diff.json
- Writes a report JSON to:
  {run_dir}/reports/outliers_report.json

Inputs (function signature in this file):
- dataset_path (str): Path to the current dataset CSV.
- run_dir (str): Stage run directory where artifacts are written.
- params (dict, optional):
  - method: str (default: "iqr"); see param_contracts.py for the full contract
  - iqr_multiplier: float (default: 1.5) — for iqr
  - action: str (default: "clip")
  - columns: List[str] (optional, default: all numeric columns)
  - lower_q: float (default: 0.01) — for quantile_clip
  - upper_q: float (default: 0.99) — for quantile_clip
  - z_threshold: float (default: 3.0) — for zscore method
  - skip_columns: List[str] (optional)

Outputs (returned dict):
- output_dataset_path (str): Path to the newly written dataset CSV.
- diff_path (str): Path to the written diff JSON.
- report_path (str): Path to the written outliers report JSON.
- skipped_columns (list): List of columns skipped and reasons.
- change_summary (dict): Summary with method, action, columns_processed.

Notes:
- produces_new_dataset_version is True for all actions (even "flag" adds new columns).
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dirs(run_dir: str) -> Dict[str, Path]:
    base = Path(run_dir)
    dv = base / "data_versions"
    diffs = base / "diffs"
    reports = base / "reports"
    dv.mkdir(parents=True, exist_ok=True)
    diffs.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    return {"base": base, "data_versions": dv, "diffs": diffs, "reports": reports}


def _write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return str(path)


def _compute_bounds(df: pd.DataFrame, col: str, method: str, params: Dict[str, Any]):
    """Compute (lower, upper) bounds for a column given the method."""
    s = df[col].dropna()
    if method == "quantile_clip":
        lower_q = float(params.get("lower_q", 0.01))
        upper_q = float(params.get("upper_q", 0.99))
        lo = float(s.quantile(lower_q))
        hi = float(s.quantile(upper_q))
    elif method == "iqr":
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        k = float(params.get("iqr_multiplier", IQR_MULTIPLIER_MIN))
        lo = q1 - k * iqr
        hi = q3 + k * iqr
    elif method == "zscore":
        z_threshold = float(params.get("z_threshold", 3.0))
        mean = float(s.mean())
        std = float(s.std())
        if std == 0:
            lo = mean
            hi = mean
        else:
            lo = mean - z_threshold * std
            hi = mean + z_threshold * std
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'quantile_clip', 'iqr', or 'zscore'.")
    return lo, hi


def run(dataset_path: str, run_dir: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:

    params = params or {}
    validate_params("handle_outliers", params)
    dirs = _ensure_dirs(run_dir)

    raw = read_raw(dataset_path)
    df = typed_view(raw)
    numbers = {c: numeric_values(df[c]) for c in df.columns}

    # Default changed from quantile_clip → iqr:
    # quantile_clip clips to the 1st/99th percentile, which on small datasets
    # (< ~30 rows) coincides with the actual data extremes, so true outliers
    # survive untouched.  IQR (Q1-1.5×IQR … Q3+1.5×IQR) is robust even on
    # small samples and is the standard choice in academic literature.
    method = params.get("method", "iqr")
    action = params.get("action", "clip")
    # "cap" is a legacy alias for "clip" (backward compat with planner)
    if action == "cap":
        action = "clip"

    numeric_cols = [c for c in df.columns if numbers[c] is not None]
    for c in numeric_cols:
        df[c] = numbers[c]
    skip_columns = set(params.get("skip_columns", []))
    candidate_cols = params.get("columns") or numeric_cols
    cols = [c for c in candidate_cols if c not in skip_columns]

    skipped_cols = [
        {"column": c, "reason": "skip_columns"}
        for c in candidate_cols if c in skip_columns
    ]

    # For "remove" action, track which rows to drop
    rows_to_drop = set()

    columns_processed: List[Dict[str, Any]] = []
    applied: List[Dict[str, Any]] = []  # kept for backward-compat in diff/report

    # Minimum non-null rows needed per column for statistical methods.
    # IQR needs at least 4 points to compute Q1/Q3 meaningfully.
    # quantile_clip needs more (the 1st/99th percentile collapses with < ~20 rows)
    # but since we now default to IQR the bar is much lower.
    _MIN_ROWS_FOR_OUTLIER = 4

    for c in cols:
        if c not in df.columns:
            continue
        if c not in numeric_cols:
            continue

        valid_count = int(df[c].dropna().shape[0])
        if valid_count < _MIN_ROWS_FOR_OUTLIER:
            skipped_cols.append({
                "column": c,
                "reason": f"too few non-null rows ({valid_count} < {_MIN_ROWS_FOR_OUTLIER}) for reliable {method} bounds",
            })
            continue

        lo, hi = _compute_bounds(df, c, method, params)

        # Identify outlier mask on original (non-null) values
        col_series = df[c]
        outlier_mask = (col_series < lo) | (col_series > hi)
        values_affected = int(outlier_mask.sum())

        col_info = {
            "column": c,
            "bounds": {"lower": lo, "upper": hi},
            "values_affected": values_affected,
        }
        columns_processed.append(col_info)

        if action == "clip":
            if values_affected:
                decimals = has_decimals(raw[c])
                raw.loc[outlier_mask, c] = [
                    cell_text(v, decimals)
                    for v in col_series[outlier_mask].clip(lower=lo, upper=hi)]
            applied.append({"column": c, "lower": lo, "upper": hi, "method": method})

        elif action == "flag":
            flag_col = f"{c}_is_outlier"
            raw[flag_col] = outlier_mask
            applied.append({"column": c, "lower": lo, "upper": hi, "method": method, "flag_column": flag_col})

        elif action == "remove":
            rows_to_drop.update(raw.index[outlier_mask].tolist())
            applied.append({"column": c, "lower": lo, "upper": hi, "method": method})

        else:
            raise ValueError(f"Unknown action: {action!r}. Use 'clip', 'flag', or 'remove'.")

    # Apply row removal after processing all columns
    # 附录 CT.7 / 清单 (13): the surviving rows' input-file positions are
    # captured before the reset and handed to generate_diff, which otherwise
    # reads the upward shift of every survivor as a modification.
    before_row_positions = [int(i) for i in raw.index]
    if action == "remove" and rows_to_drop:
        raw = raw.drop(index=list(rows_to_drop))
        before_row_positions = [int(i) for i in raw.index]
        raw = raw.reset_index(drop=True)

    out_path = version_path(dirs, dataset_path, "handle_outliers", params)
    write_csv(raw, out_path)

    # Every other mutating tool (handle_missing/deduplicate/coerce_types/...)
    # gets its diff from generate_diff.py, which is what U.6's
    # execution_plan.steps[].impact reads (rows_removed/rows_modified/
    # cells_changed under diff["changes"]). This tool used to hand-roll its
    # own "MVP diff" with an "applied" list and no "changes" key — silently
    # correct for a human reading outliers_report.json, but invisible to
    # _risk_tier_for_step(), which would always compute impact={0,0,0} here
    # regardless of what actually got clipped. Switched to the shared tool
    # so lineage/impact is real for this step like it is for every other one.
    diff = diff_run(dataset_path, str(out_path),
                    params={"before_row_positions": before_row_positions},
                    run_dir=run_dir)
    diff_path = diff["diff_path"]

    report_path = _write_json(
        dirs["reports"] / "outliers_report.json",
        {
            "tool": "handle_outliers",
            "dataset_path": dataset_path,
            "output_dataset_path": str(out_path),
            "generated_at": _utc_now(),
            "applied": applied,
            "skipped_columns": skipped_cols,
            "params": params,
        },
    )

    change_summary = {
        "method": method,
        "action": action,
        "columns_processed": columns_processed,
    }

    result = {
        "output_dataset_path": str(out_path),
        "diff_path": str(diff_path),
        "report_path": report_path,
        "skipped_columns": skipped_cols,
        "change_summary": change_summary,
    }
    if params.get("version_label") and action == "remove":
        result["row_alignment"] = {"kept": before_row_positions, "reason": "outlier",
                                   "match": None, "duplicate_of": []}
    return result
