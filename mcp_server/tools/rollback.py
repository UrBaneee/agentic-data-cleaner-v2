# mcp_server/tools/rollback.py
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import json
import shutil

"""
Tool: rollback (WARNING: current implementation is NOT a real rollback)

What this tool does (as implemented today):
- Reads two CSV files (before_path and after_path).
- Computes a lightweight stats-level diff:
  - row/column counts, columns added/removed
  - average missing ratio before/after
- Writes a diff JSON to:
  {run_dir}/diffs/{after_stem}.diff.json

Inputs:
- before_path (str): Path to the "before" dataset CSV.
- after_path (str): Path to the "after" dataset CSV.
- params (Dict[str, Any]): Currently unused.
- run_dir (str): Stage run directory where artifacts are written.

Outputs (returned dict):
- diff_path (str): Path to the written diff JSON.

IMPORTANT NOTE:
- Despite being named "rollback", this tool does NOT revert any dataset or restore prior versions.
- It only produces a diff artifact. A real rollback would need to select a safe prior dataset
  version and set the pipeline's current dataset to that version.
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
    """
    Rollback tool (MVP).

    Expected params:
      - target_dataset_path: str   (required)
      - copy_to: str (optional) -> where to copy the rolled-back dataset inside run_dir, default: run_dir/data_versions/rollback.csv
    """
    params = params or {}
    dirs = _ensure_dirs(run_dir)

    target = params.get("target_dataset_path")
    if not target:
        raise ValueError("rollback requires params['target_dataset_path']")

    target_path = Path(target)
    if not target_path.exists():
        raise FileNotFoundError(f"rollback target not found: {target}")

    copy_to = params.get("copy_to")
    if copy_to:
        out_path = Path(copy_to)
    else:
        out_path = Path(run_dir) / "data_versions" / \
            f"{target_path.stem}__rollback.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(target_path, out_path)

    report_path = _write_json(
        dirs["reports"] / "rollback_report.json",
        {
            "tool": "rollback",
            "generated_at": _utc_now(),
            "from": dataset_path,
            "target_dataset_path": str(target_path),
            "output_dataset_path": str(out_path),
        },
    )

    return {
        "output_dataset_path": str(out_path),
        "report_path": report_path,
    }
