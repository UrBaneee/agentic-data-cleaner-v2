# mcp_server/tools/generate_diff.py
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path

import pandas as pd

from ._utils import ensure_dirs, read_csv, write_json, utc_now

_MAX_SAMPLE_ROWS = 5
_MAX_COLUMNS_WITH_CHANGES = 10


def _row_keys(df: "pd.DataFrame") -> List[Tuple[str, ...]]:
    """Hashable, order-preserving key per row (whole row, as strings)."""
    if df.empty:
        return []
    return [tuple(row) for row in df.astype(str).to_numpy().tolist()]


def _declared_pairs(
    positions: Optional[Sequence[Any]], n_before: int, n_after: int
) -> Optional[List[Tuple[int, int]]]:
    """(before_row, after_row) pairs from a caller-declared alignment.

    `positions[k]` is the 0-based row position, IN THE BEFORE FILE, of the
    k-th row of the after file (None for a row with no before counterpart).
    A tool that drops rows knows this exactly; the CSV rewrite is what
    destroys it (`_utils.write_csv` writes index=False).

    Returns None — meaning "fall back to inference" — if the declaration is
    missing or does not describe this pair of files. A wrong declaration must
    never be trusted silently.
    """
    if positions is None:
        return None
    try:
        seq = list(positions)
    except TypeError:
        return None
    if len(seq) != n_after:
        return None

    pairs: List[Tuple[int, int]] = []
    for a_pos, b_pos in enumerate(seq):
        if b_pos is None:
            continue
        try:
            b = int(b_pos)
        except (TypeError, ValueError):
            return None
        if not 0 <= b < n_before:
            return None
        pairs.append((b, a_pos))
    return pairs


def _content_pairs(before: "pd.DataFrame", after: "pd.DataFrame") -> List[Tuple[int, int]]:
    """Order-preserving content alignment, for callers that declared nothing.

    Every mutating tool in this repo rewrites rows in place and only ever
    DROPS rows (deduplicate, post-imputation dedup, outlier removal) — it
    never reorders them. So the after file is the before file with some rows
    deleted and some cells edited, and a longest-common-subsequence match on
    whole-row keys recovers which surviving row is which.

    `equal` blocks are unchanged rows. Inside a `replace` block the first
    min(len) rows are paired positionally: those are edited survivors, and
    the leftover is what was dropped (or added). This is exact for a
    drop-only step and for an edit-only step; a step that drops AND edits
    rows in the same block can mispair within that block, which is bounded
    by the block, unlike the whole-file shift it replaces.

    autojunk is off on purpose: it discards elements occurring in >1% of a
    sequence of 200+ items, i.e. exactly the duplicate rows a deduplicate
    step is called on.
    """
    matcher = SequenceMatcher(a=_row_keys(before), b=_row_keys(after), autojunk=False)
    pairs: List[Tuple[int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            pairs.extend(zip(range(i1, i2), range(j1, j2)))
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            pairs.extend(zip(range(i1, i1 + n), range(j1, j1 + n)))
    return pairs


def _build_changes(
    before_path: str,
    after_path: str,
    before_row_positions: Optional[Sequence[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Compute per-column change samples between two CSVs.

    Returns None if either file cannot be read.

    附录 CT.7 / 清单 (13): this used to align before/after on the DataFrame
    index (`before.index.intersection(after.index)`). Both frames are read
    fresh from disk, so the index is just the file row position — after a
    row-removing step the survivors shift up and every shifted row was read
    as "modified". `rows_modified` and `cells_changed` were inflated for
    every deduplicate / outlier-removal / post-imputation-dedup step, and
    those feed U.5 escalation rule 2 via mcp_app._IMPACT_CELLS_CHANGED_THRESHOLD.
    Alignment is now, in order of preference: the caller's declared row
    mapping, position (when the row count is unchanged), or content.

    `rows_added` / `rows_removed` keep their frozen U.6 definition (the row
    count delta) and are deliberately NOT recomputed from the alignment —
    they were already exact, and 硬约束 7 forbids moving a frozen meaning.
    """
    try:
        before = read_csv(before_path)
        after = read_csv(after_path)
    except Exception:
        return None

    rows_added = max(len(after) - len(before), 0)
    rows_removed = max(len(before) - len(after), 0)

    pairs = _declared_pairs(before_row_positions, len(before), len(after))
    if pairs is not None:
        row_alignment = "declared"
    elif len(before) == len(after):
        pairs = [(i, i) for i in range(len(before))]
        row_alignment = "positional"
    else:
        pairs = _content_pairs(before, after)
        row_alignment = "content"

    before_rows = [b for b, _ in pairs]
    after_rows = [a for _, a in pairs]
    before_aligned = before.iloc[before_rows].reset_index(drop=True)
    after_aligned = after.iloc[after_rows].reset_index(drop=True)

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
        # `row` stays the after-file row position (it was the shared index
        # before; for a step that removes rows the two files no longer agree,
        # and the after file is the one a reader opens). `row_before` is
        # additive so the pairing is inspectable.
        sample = [
            {
                "row": int(after_rows[pos]),
                "row_before": int(before_rows[pos]),
                "before": str(before_aligned.at[pos, col]),
                "after": str(after_aligned.at[pos, col]),
            }
            for pos in sample_rows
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
        # Additive (附录 U.11): how the two files were paired up, so a reader
        # can tell an exact comparison from an inferred one instead of having
        # to know which tool wrote the diff.
        "row_alignment": row_alignment,
        "rows_compared": len(pairs),
    }


def run(before_path: str, after_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    d = ensure_dirs(run_dir)
    before = read_csv(before_path)
    after = read_csv(after_path)

    # Build per-column changes section gracefully.
    # params["before_row_positions"]: optional caller-declared row mapping —
    # see _declared_pairs. Tools that drop rows pass it; everything else
    # leaves it out and gets positional/content alignment.
    try:
        changes = _build_changes(
            before_path, after_path, (params or {}).get("before_row_positions")
        )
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
