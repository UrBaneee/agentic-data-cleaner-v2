# mcp_server/tools/generate_report.py
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import json

"""
Tool: generate_report

What this tool does (as implemented - MVP):
- Builds a final summary JSON that links to key artifacts produced during the run
  (profiling / metrics / validation / diffs / final output path).
- Writes the final report JSON to:
  {run_dir}/reports/final_report.json

Inputs (function signature in this file):
- dataset_path (str): Path to the current dataset CSV (or the dataset being reported on).
- run_dir (str): Stage run directory where artifacts are written.
- params (dict, optional):
  - plan_id
  - metrics_report_path
  - profiling_report_path
  - validation_report_path
  - diff_paths: list[str]
  - output_dataset_path
  - extra: dict

Outputs (returned dict):
- report_path (str): Path to the written final report JSON.

Side effects:
- Writes a final report JSON file under run_dir/reports/.
Notes:
- This report is an MVP placeholder; extend it with richer before/after previews,
  schema diffs, and per-step summaries as needed.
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

    final = {
        "tool": "generate_report",
        "generated_at": _utc_now(),
        "dataset_path": dataset_path,
        "output_dataset_path": params.get("output_dataset_path"),
        "plan_id": params.get("plan_id"),
        "artifacts": {
            "profiling_report_path": params.get("profiling_report_path"),
            "metrics_report_path": params.get("metrics_report_path"),
            "validation_report_path": params.get("validation_report_path"),
            "diff_paths": params.get("diff_paths") or [],
        },
        "summary": {
            "status": "mock report generated",
            "notes": "MVP final report. Extend with richer metrics, before/after previews, and schema diffs.",
        },
        "extra": params.get("extra") or {},
    }

    report_path = _write_json(dirs["reports"] / "final_report.json", final)
    return {"report_path": report_path}
