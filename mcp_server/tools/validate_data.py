# mcp_server/tools/validate_data.py
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List

import json
import re
import pandas as pd

from ._utils import read_csv

"""
Tool: validate_data

What this tool does (as implemented - MVP validation gate):
- Reads the input CSV into a DataFrame.
- Runs basic validation checks based on optional params:
  - required_columns: columns that must exist
  - no_null_columns: columns that must not contain any nulls
  - max_missing_ratio_avg: maximum allowed average missing ratio across the dataset
  - value_ranges: {column_name: {"min": X, "max": Y}} — for numeric columns, check
      that all non-null values fall within [min, max]. Either min or max may be absent
      (one-sided bound).
  - patterns: {column_name: "regex_string"} — for object columns, check that all
      non-null values match the given regex.
  - unique_columns: list of column names that must have no duplicate values.
  - min_rows: dataset must have at least this many rows.
- Produces a validation report JSON to:
  {run_dir}/reports/validation_report.json

Inputs (function signature in this file):
- dataset_path (str): Path to the current dataset CSV.
- run_dir (str): Stage run directory where artifacts are written.
- params (dict, optional):
  - required_columns: List[str]
  - no_null_columns: List[str]
  - max_missing_ratio_avg: float
  - value_ranges: Dict[str, {"min": number, "max": number}]
  - patterns: Dict[str, str]
  - unique_columns: List[str]
  - min_rows: int

Outputs (returned dict):
- validation_passed (bool)
- violations (List[dict])
- checks_run (List[str]): list of check type names that were executed
- report_path (str): Path to the written validation report JSON.

Side effects:
- Writes a report JSON file under run_dir/reports/.
"""

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dirs(run_dir: str) -> Dict[str, Path]:
    base = Path(run_dir)
    (base / "reports").mkdir(parents=True, exist_ok=True)
    return {"base": base, "reports": base / "reports"}


def _write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return str(path)


def _to_native(val):
    """Convert numpy scalar types to Python native types."""
    if hasattr(val, "item"):
        return val.item()
    return val


def run(dataset_path: str, run_dir: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:

    params = params or {}
    dirs = _ensure_dirs(run_dir)

    df = read_csv(dataset_path)
    violations: List[Dict[str, Any]] = []
    checks_run: List[str] = []

    # --- existing check: required_columns ---
    required_columns = params.get("required_columns") or []
    if required_columns:
        checks_run.append("required_columns")
        for c in required_columns:
            if c not in df.columns:
                violations.append({"type": "missing_required_column", "column": c})

    # --- existing check: no_null_columns ---
    no_null_columns = params.get("no_null_columns") or []
    if no_null_columns:
        checks_run.append("no_null_columns")
        for c in no_null_columns:
            if c in df.columns:
                null_cnt = int(df[c].isna().sum())
                if null_cnt > 0:
                    violations.append(
                        {"type": "nulls_not_allowed", "column": c, "null_count": null_cnt})

    # --- existing check: max_missing_ratio_avg ---
    max_missing_ratio_avg = params.get("max_missing_ratio_avg")
    if max_missing_ratio_avg is not None:
        checks_run.append("max_missing_ratio_avg")
        avg_missing = float(df.isna().mean().mean()) if len(
            df) and len(df.columns) else 0.0
        if avg_missing > float(max_missing_ratio_avg):
            violations.append(
                {
                    "type": "missing_ratio_too_high",
                    "avg_missing_ratio": avg_missing,
                    "threshold": float(max_missing_ratio_avg),
                }
            )

    # --- new check: value_ranges ---
    value_ranges = params.get("value_ranges") or {}
    if value_ranges:
        checks_run.append("value_ranges")
        for col, bounds in value_ranges.items():
            try:
                if col not in df.columns:
                    continue
                series = df[col].dropna()
                min_val = bounds.get("min")
                max_val = bounds.get("max")

                mask = pd.Series([False] * len(series), index=series.index)
                if min_val is not None:
                    mask = mask | (series < min_val)
                if max_val is not None:
                    mask = mask | (series > max_val)

                bad = series[mask]
                if len(bad) > 0:
                    sample = [_to_native(v) for v in bad.head(3).tolist()]
                    violations.append({
                        "type": "value_out_of_range",
                        "column": col,
                        "min": min_val,
                        "max": max_val,
                        "violations_count": int(len(bad)),
                        "sample_values": sample,
                    })
            except Exception as e:
                violations.append({
                    "type": "check_error",
                    "check": f"value_ranges[{col}]",
                    "error": str(e),
                })

    # --- new check: patterns ---
    patterns = params.get("patterns") or {}
    if patterns:
        checks_run.append("patterns")
        for col, pattern in patterns.items():
            try:
                if col not in df.columns:
                    continue
                series = df[col].dropna().astype(str)
                compiled = re.compile(pattern)
                bad = series[~series.apply(lambda v: bool(compiled.fullmatch(v)))]
                if len(bad) > 0:
                    sample = [str(v) for v in bad.head(3).tolist()]
                    violations.append({
                        "type": "pattern_mismatch",
                        "column": col,
                        "pattern": pattern,
                        "violations_count": int(len(bad)),
                        "sample_values": sample,
                    })
            except Exception as e:
                violations.append({
                    "type": "check_error",
                    "check": f"patterns[{col}]",
                    "error": str(e),
                })

    # --- new check: unique_columns ---
    unique_columns = params.get("unique_columns") or []
    if unique_columns:
        checks_run.append("unique_columns")
        for col in unique_columns:
            try:
                if col not in df.columns:
                    continue
                series = df[col].dropna()
                duplicated_mask = series.duplicated(keep=False)
                dup_values = series[duplicated_mask]
                # get unique duplicated values
                seen = set()
                unique_dups = []
                for v in dup_values:
                    key = _to_native(v)
                    if key not in seen:
                        seen.add(key)
                        unique_dups.append(key)
                    if len(unique_dups) >= 3:
                        break

                if len(dup_values) > 0:
                    violations.append({
                        "type": "uniqueness_violated",
                        "column": col,
                        "duplicate_count": int(len(dup_values)),
                        "sample_duplicates": unique_dups,
                    })
            except Exception as e:
                violations.append({
                    "type": "check_error",
                    "check": f"unique_columns[{col}]",
                    "error": str(e),
                })

    # --- new check: min_rows ---
    min_rows = params.get("min_rows")
    if min_rows is not None:
        checks_run.append("min_rows")
        try:
            actual_rows = len(df)
            if actual_rows < int(min_rows):
                violations.append({
                    "type": "row_count_too_low",
                    "actual_rows": actual_rows,
                    "min_rows": int(min_rows),
                })
        except Exception as e:
            violations.append({
                "type": "check_error",
                "check": "min_rows",
                "error": str(e),
            })

    validation_passed = len(violations) == 0

    report = {
        "tool": "validate_data",
        "dataset_path": dataset_path,
        "generated_at": _utc_now(),
        "validation_passed": validation_passed,
        "violations": violations,
        "checks_run": checks_run,
        "params": params,
    }
    report_path = _write_json(
        dirs["reports"] / "validation_report.json", report)

    return {
        "validation_passed": validation_passed,
        "violations": violations,
        "checks_run": checks_run,
        "report_path": report_path,
    }
