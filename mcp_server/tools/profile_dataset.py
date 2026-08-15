# mcp_server/tools/profile_dataset.py
from __future__ import annotations
from typing import Any, Dict, Optional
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
    return profiling_run(dataset_path=ds, params=params, run_dir=rd)
