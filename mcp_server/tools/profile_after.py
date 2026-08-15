# mcp_server/tools/profile_after.py
from __future__ import annotations
from typing import Any, Dict, Optional
from pathlib import Path

from mcp_server.tools.profiling import run as profiling_run


def run(
    dataset_path: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    run_dir: Optional[str] = None,
    inputs: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> Dict[str, Any]:
    inputs = inputs or {}
    params = params or {}

    ds = dataset_path or inputs.get(
        "dataset_path") or params.get("dataset_path")
    rd = run_dir or params.get("run_dir") or inputs.get("run_dir")
    if not ds:
        raise ValueError("profile_after missing dataset_path")
    if not rd:
        raise ValueError("profile_after missing run_dir")

    out = profiling_run(dataset_path=ds, params=params, run_dir=rd)

    # Rename report for clarity (doesn't change profiling internals)
    report_path = Path(rd) / "reports" / "profile_after.json"
    prof = out.get("profile") or {}
    report_path.write_text(
        __import__("json").dumps(prof, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "profile_after": prof,
        "profile_after_path": str(report_path),
    }
