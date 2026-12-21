# mcp_server/tools/extract_patterns.py
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List

import json
import pandas as pd

from ._utils import read_csv

"""
Tool: extract_patterns

What this tool does (as implemented - MVP heuristics):
- Reads the input CSV into a DataFrame.
- Detects simple "dirty data patterns" using heuristics:
  - High average missing ratio (avg_missing_ratio > 0.05) -> "high_missing_ratio"
  - Any duplicated rows -> "duplicate_rows"
  - Messy column names (spaces or leading/trailing whitespace) -> "messy_column_names"
- Writes a report JSON to:
  {run_dir}/reports/patterns.json

Inputs (function signature in this file):
- dataset_path (str): Path to the current dataset CSV.
- run_dir (str): Stage run directory where artifacts are written.
- params (dict, optional): Currently only recorded in the report (no behavioral impact).

Outputs (returned dict):
- detected_patterns (List[str])
- common_issues (List[str])
- report_path (str): Path to the written patterns report JSON.

Side effects:
- Writes a report JSON file under run_dir/reports/.
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dirs(run_dir: str) -> Dict[str, Path]:
    base = Path(run_dir)
    reports = base / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    return {"base": base, "reports": reports}


def _write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return str(path)


def run(dataset_path: str, run_dir: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params = params or {}
    dirs = _ensure_dirs(run_dir)

    df = read_csv(dataset_path)

    detected_patterns: List[str] = []
    common_issues: List[str] = []

    # Missing values pattern
    avg_missing = float(df.isna().mean().mean()) if len(
        df) and len(df.columns) else 0.0
    if avg_missing > 0.05:
        detected_patterns.append("high_missing_ratio")
        common_issues.append("missing_values")

    # Duplicates pattern
    dup_count = int(df.duplicated().sum()) if len(df) else 0
    if dup_count > 0:
        detected_patterns.append("duplicate_rows")
        common_issues.append("duplicates")

    # Mixed casing / whitespace in column names
    cols = list(df.columns)
    if any((" " in c) for c in cols) or any((c != c.strip()) for c in cols):
        detected_patterns.append("messy_column_names")
        common_issues.append("schema_inconsistency")

    report = {
        "tool": "extract_patterns",
        "dataset_path": dataset_path,
        "generated_at": _utc_now(),
        "avg_missing_ratio": avg_missing,
        "duplicate_count": dup_count,
        "detected_patterns": detected_patterns,
        "common_issues": common_issues,
        "params": params,
    }
    report_path = _write_json(dirs["reports"] / "patterns.json", report)

    return {
        "detected_patterns": detected_patterns,
        "common_issues": common_issues,
        "report_path": report_path,
    }
