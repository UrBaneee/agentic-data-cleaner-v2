# mcp_server/tools/compute_metrics.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List, Tuple

import json
import pandas as pd

from ._utils import read_csv

"""
Tool: compute_metrics

What this tool does (as implemented - MVP lightweight metrics):
- Reads the input CSV into a DataFrame.
- Computes lightweight dataset stats:
  - row_count, column_count
  - missing_ratio_avg
  - duplicate_count and duplicate_ratio
  - list of numeric columns
- Optionally compares against a baseline dataset (params["baseline_path"]) to estimate:
  - data_loss_ratio (based on row count reduction)
  - schema_stability_score (Jaccard similarity of column sets)
- Estimates reversibility_score:
  - 1.0 if params contains diff_path
  - otherwise 0.8 (MVP heuristic)
- Writes a metrics report JSON to:
  {run_dir}/reports/metrics.json

Inputs (function signature in this file):
- dataset_path (str): Path to the current dataset CSV.
- run_dir (str): Stage run directory where artifacts are written.
- params (dict, optional):
  - baseline_path: str (optional)
  - diff_path: str (optional)

Outputs (returned dict):
- data_loss_ratio (float)
- schema_stability_score (float)
- reversibility_score (float)
- report_path (str): Path to the written metrics report JSON.

Side effects:
- Writes a report JSON file under run_dir/reports/.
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


def _basic_stats(df: pd.DataFrame) -> Dict[str, Any]:
    # lightweight stats
    n_rows = int(len(df))
    n_cols = int(len(df.columns))
    missing_ratio_avg = float(df.isna().mean().mean()
                              ) if n_rows and n_cols else 0.0

    # duplicates ratio
    dup_count = int(df.duplicated().sum()) if n_rows else 0
    dup_ratio = float(dup_count / n_rows) if n_rows else 0.0

    num_cols = df.select_dtypes(include="number").columns.tolist()
    return {
        "row_count": n_rows,
        "column_count": n_cols,
        "missing_ratio_avg": missing_ratio_avg,
        "duplicate_count": dup_count,
        "duplicate_ratio": dup_ratio,
        "numeric_columns": num_cols,
    }


def run(dataset_path: str, run_dir: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Compute simple quality metrics on the current dataset.
    Optionally accepts:
      - params["baseline_path"]: compare with baseline to estimate data_loss_ratio
      - params["diff_path"]: if present, use it to estimate reversibility_score
    """
    params = params or {}
    dirs = _ensure_dirs(run_dir)

    df = read_csv(dataset_path)
    stats = _basic_stats(df)

    baseline_path = params.get("baseline_path")
    data_loss_ratio = 0.0
    if baseline_path and Path(baseline_path).exists():
        base_df = read_csv(baseline_path)
        base_rows = max(int(len(base_df)), 1)
        data_loss_ratio = float(max(base_rows - int(len(df)), 0) / base_rows)

    # schema stability: 1.0 if columns identical; otherwise penalize
    schema_stability_score = 1.0
    if baseline_path and Path(baseline_path).exists():
        base_df = pd.read_csv(baseline_path, nrows=0)
        cols_before = set(base_df.columns)
        cols_after = set(df.columns)
        if cols_before or cols_after:
            inter = len(cols_before & cols_after)
            union = max(len(cols_before | cols_after), 1)
            schema_stability_score = float(inter / union)

    # reversibility: if there is a diff file, treat as reversible for MVP
    reversibility_score = 1.0 if params.get("diff_path") else 0.8

    report = {
        "tool": "compute_metrics",
        "dataset_path": dataset_path,
        "generated_at": _utc_now(),
        "stats": stats,
        "data_loss_ratio": data_loss_ratio,
        "schema_stability_score": schema_stability_score,
        "reversibility_score": reversibility_score,
        "notes": "MVP metrics (lightweight, fast).",
    }
    report_path = _write_json(dirs["reports"] / "metrics.json", report)

    return {
        "data_loss_ratio": data_loss_ratio,
        "schema_stability_score": schema_stability_score,
        "reversibility_score": reversibility_score,
        "report_path": report_path,
    }
