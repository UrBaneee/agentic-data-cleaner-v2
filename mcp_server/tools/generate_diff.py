# mcp_server/tools/generate_diff.py
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pathlib import Path

from ._utils import ensure_dirs, read_csv, write_json, utc_now

_MAX_SAMPLE_ROWS = 5
_MAX_COLUMNS_WITH_CHANGES = 10


def _build_changes(before_path: str, after_path: str) -> Optional[Dict[str, Any]]:
    """Compute per-column change samples between two CSVs.

    Returns None if either file cannot be read.
    """
    try:
        before = read_csv(before_path)
        after = read_csv(after_path)
    except Exception:
        return None

    rows_added = max(len(after) - len(before), 0)
    rows_removed = max(len(before) - len(after), 0)

    # Align on index (inner join on index)
    common_index = before.index.intersection(after.index)
    before_aligned = before.loc[common_index]
    after_aligned = after.loc[common_index]

    common_cols = [c for c in before.columns if c in after.columns]

    columns_with_changes: List[Dict[str, Any]] = []
    total_cells_changed = 0
    any_col_changed = None  # union across ALL common cols, not just the
                             # capped-at-10 columns_with_changes list below —
                             # needed for U.6's rows_modified (附录 U)

    for col in common_cols:
        b_col = before_aligned[col].astype(str)
        a_col = after_aligned[col].astype(str)

        changed_mask = b_col != a_col
        any_col_changed = changed_mask if any_col_changed is None else (any_col_changed | changed_mask)
        changed_count = int(changed_mask.sum())
        if changed_count == 0:
            continue

        total_cells_changed += changed_count

        changed_rows = changed_mask[changed_mask].index
        sample_rows = changed_rows[:_MAX_SAMPLE_ROWS]
        sample = [
            {
                "row": int(row),
                "before": str(before_aligned.at[row, col]),
                "after": str(after_aligned.at[row, col]),
            }
            for row in sample_rows
        ]

        columns_with_changes.append({
            "column": col,
            "cells_changed": changed_count,
            "sample": sample,
        })

    # Sort by cells_changed descending, cap at max
    columns_with_changes.sort(key=lambda x: x["cells_changed"], reverse=True)
    columns_with_changes = columns_with_changes[:_MAX_COLUMNS_WITH_CHANGES]

    rows_modified = int(any_col_changed.sum()) if any_col_changed is not None else 0

    return {
        "rows_added": rows_added,
        "rows_removed": rows_removed,
        "rows_modified": rows_modified,
        "cells_changed": total_cells_changed,
        "columns_with_changes": columns_with_changes,
    }


def run(before_path: str, after_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    d = ensure_dirs(run_dir)
    before = read_csv(before_path)
    after = read_csv(after_path)

    # Build per-column changes section gracefully
    try:
        changes = _build_changes(before_path, after_path)
    except Exception:
        changes = None

    diff = {
        "before": before_path,
        "after": after_path,
        "generated_at": utc_now(),
        "row_count": {"before": int(before.shape[0]), "after": int(after.shape[0])},
        "col_count": {"before": int(before.shape[1]), "after": int(after.shape[1])},
        "columns_added": sorted(list(set(after.columns) - set(before.columns))),
        "columns_removed": sorted(list(set(before.columns) - set(after.columns))),
        "missing_ratio_avg": {
            "before": float(before.isna().mean().mean()),
            "after": float(after.isna().mean().mean()),
        },
        "note": "Lightweight diff (stats-level, not row-level).",
        "changes": changes,
    }

    name = Path(after_path).stem + ".diff.json"
    out = Path(d["diffs"]) / name
    write_json(diff, out)

    return {"diff_path": str(out)}
