"""
Tool: repair_magnitude

Writes the amounts the enforcer found to be scaled by a power of ten (K9 (2)).
It decides nothing: `repairs` is {column: {row position: text}}, set by the
executor only.
"""
from __future__ import annotations

from typing import Any, Dict

from ._utils import version_path, ensure_dirs, read_raw, write_csv
from .generate_diff import run as diff_run
from .param_contracts import validate_params


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("repair_magnitude", params)
    d = ensure_dirs(run_dir)
    raw = read_raw(dataset_path)
    changed = {}
    for column, cells in (params.get("repairs") or {}).items():
        position = raw.columns.get_loc(column)
        for row, text in cells.items():
            raw.iat[int(row), position] = text
        changed[column] = len(cells)

    out_path = version_path(d, dataset_path, "repair_magnitude", params)
    output_dataset_path = write_csv(raw, out_path)
    diff = diff_run(dataset_path, output_dataset_path, params={}, run_dir=run_dir)
    return {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
        "change_summary": {"cells_repaired": changed},
    }
