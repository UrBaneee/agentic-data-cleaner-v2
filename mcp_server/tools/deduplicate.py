# mcp_server/tools/deduplicate.py
from __future__ import annotations
from typing import Any, Dict

import pandas as pd
from pathlib import Path

from ._utils import version_path, ensure_dirs, read_raw, typed_view, write_csv
from .generate_diff import run as diff_run
from .param_contracts import validate_params

"""
Tool: deduplicate

What this tool does (as implemented):
- Reads the input CSV into a DataFrame.
- Removes duplicate rows:
  - If params["method"] == "exact" (default): use df.drop_duplicates()
    - If params["subset"] is provided (e.g., ["email"]), drop duplicates based on those columns.
    - Otherwise, drop fully duplicated rows.
  - If params["method"] == "fuzzy":
    - Requires params["subset"] — list of columns to match on (empty is rejected)
    - Uses rapidfuzz for similarity matching (conditional import — if not installed, falls back to exact)
    - threshold = params.get("threshold", 92) — similarity score 0-100
    - Algorithm: for each column in subset, compute token_sort_ratio between all pairs
    - Performance: block by first character of first subset column; cap at max_comparisons
    - Group similar records, keep the first occurrence (stable sort by index)
- Writes a new dataset version to:
  {run_dir}/data_versions/{dataset_stem}__deduplicate.csv
- Generates a diff artifact via diff_run(...) and writes it under:
  {run_dir}/diffs/...

Inputs:
- dataset_path (str): Path to the current dataset CSV.
- params (Dict[str, Any]):
  - method (str, optional): "exact" (default) or "fuzzy"
  - subset (List[str], optional): columns to consider when deduplicating.
  - threshold (int, optional): similarity score 0-100 for fuzzy (default 92)
  - max_comparisons (int, optional): cap on pairwise comparisons (default 50000)
- run_dir (str): Stage run directory where artifacts are written.

Outputs (returned dict):
- output_dataset_path (str): Path to the newly written dataset CSV.
- diff_path (str): Path to the generated diff JSON.
- change_summary (dict): Summary with method, threshold, rows_before, rows_removed, groups_merged.

Side effects:
- Produces a new dataset version (CSV).
- Produces a diff artifact.
"""


def _duplicate_of(frame, subset, kept):
    """[removed row, kept row it matched] pairs, or None when that cannot be told."""
    keys = frame.groupby(list(subset or frame.columns), dropna=False, sort=False).ngroup().to_numpy()
    first = {}
    for row in kept:
        first.setdefault(int(keys[row]), row)
    pairs = [[row, first.get(int(keys[row]))]
             for row in sorted(set(range(len(frame))) - set(kept))]
    return None if any(other is None for _, other in pairs) else pairs


def _fuzzy_dedup(df, subset, threshold, max_comparisons, matches=None):
    """
    Perform fuzzy deduplication using rapidfuzz.
    Returns (deduplicated_df, groups_merged).
    """
    try:
        from rapidfuzz.fuzz import token_sort_ratio
    except ImportError:
        return df, 0, True  # (result_df, groups_merged, fell_back)

    if not subset:
        return df, 0, False

    # Sort by index for stability
    df = df.sort_index()

    # Union-Find for grouping similar rows
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[py] = px

    indices = list(range(len(df)))
    first_col = subset[0]

    # Block by first character of the first subset column to avoid O(n^2)
    blocks: Dict[str, list] = {}
    col_vals = df[first_col].fillna("").astype(str).tolist()
    for idx in indices:
        key = col_vals[idx][:1].lower() if col_vals[idx] else ""
        blocks.setdefault(key, []).append(idx)

    comparisons_done = 0
    for block_indices in blocks.values():
        if len(block_indices) < 2:
            continue
        n = len(block_indices)
        for i in range(n):
            for j in range(i + 1, n):
                if comparisons_done >= max_comparisons:
                    break
                row_i = block_indices[i]
                row_j = block_indices[j]
                # Check similarity across all subset columns (case-insensitive)
                similar = True
                for col in subset:
                    val_i = str(df.iloc[row_i][col]).lower() if not _is_null(df.iloc[row_i][col]) else ""
                    val_j = str(df.iloc[row_j][col]).lower() if not _is_null(df.iloc[row_j][col]) else ""
                    score = token_sort_ratio(val_i, val_j)
                    if score < threshold:
                        similar = False
                        break
                comparisons_done += 1
                if similar:
                    union(row_i, row_j)
            if comparisons_done >= max_comparisons:
                break

    # Keep first occurrence in each group
    seen_roots = set()
    keep_mask = []
    groups_merged = 0
    for i in range(len(df)):
        root = find(i)
        if root not in seen_roots:
            seen_roots.add(root)
            keep_mask.append(True)
        else:
            keep_mask.append(False)
            groups_merged += 1
    if matches is not None:
        first = {}
        for i in range(len(df)):
            kept_row = first.setdefault(find(i), i)
            if kept_row != i:
                matches.append([i, kept_row])

    # Index deliberately NOT reset: run() reads it to tell generate_diff which
    # before-row each survivor came from (附录 CT.7). write_csv writes
    # index=False, so nothing downstream sees it.
    result_df = df[keep_mask]
    return result_df, groups_merged, False


def _is_null(val):
    import pandas as pd
    try:
        return pd.isna(val)
    except (TypeError, ValueError):
        return False


def _identical_texts(compare, raw):
    """What two rows must share to be copies: their text now and, for cells this
    call filled or repaired, their text before that. Two estimates that differ
    must not be merged because both cells were blank."""
    if compare is raw:
        return raw
    return pd.concat([compare, raw], axis=1, ignore_index=True)


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("deduplicate", params)
    d = ensure_dirs(run_dir)
    raw = read_raw(dataset_path)
    # `compare_as` (set by the executor) gives filled cells their earlier text
    # for comparing; the output keeps the filled value.
    compare = raw
    if params.get("compare_as"):
        compare = raw.copy()
        for col, cells in params["compare_as"].items():
            for row, text in cells.items():
                compare.at[int(row), col] = text
    df = typed_view(compare)  # rows are compared by value, written as original text

    method = params.get("method", "exact")
    groups = None  # per row: the group of rows treated as the same record
    match = "exact"
    rows_before = len(df)
    groups_merged = 0
    fell_back = False
    warning_msg = None

    if method == "fuzzy":
        subset = params.get("subset") or []
        # Default raised from 85 → 92: at 85% token_sort_ratio, sequentially
        # numbered strings (e.g. "Employee 1" / "Employee 10") and formatted IDs
        # can chain together via Union-Find, collapsing thousands of rows into one.
        # 92% is still permissive enough to catch real typo/variant duplicates.
        threshold = int(params.get("threshold", 92))
        max_comparisons = int(params.get("max_comparisons", 50000))

        fuzzy_matches: list = []
        df2, groups_merged, fell_back = _fuzzy_dedup(
            df, subset, threshold, max_comparisons, fuzzy_matches)
        groups, match = fuzzy_matches, "fuzzy"
        if fell_back:
            # rapidfuzz not installed, fall back to exact
            subset_list = subset if subset else None
            if subset_list:
                df2 = df.drop_duplicates(subset=subset_list, keep="first")
            else:
                df2 = df.drop_duplicates(keep="first")
            method, match, groups = "exact", "exact", None
            warning_msg = "rapidfuzz not installed; falling back to exact deduplication"
    else:
        # Default: exact
        subset = params.get("subset")
        if params.get("raw_text_compare"):
            # only rows whose text is identical in every cell (K6)
            df2 = df.loc[~_identical_texts(compare, raw).duplicated(keep="first")]
        elif subset:
            df2 = df.drop_duplicates(subset=subset, keep="first")
        else:
            df2 = df.drop_duplicates(keep="first")

    rows_after = len(df2)
    rows_removed = rows_before - rows_after

    out_path = version_path(d, dataset_path, "deduplicate", params)
    output_dataset_path = write_csv(raw.loc[df2.index], out_path)

    # 附录 CT.7 / 清单 (13): declare which before-row each surviving row is.
    # df2 comes from drop_duplicates / boolean masking, both of which keep the
    # original positions in the index; write_csv drops them on the way out, so
    # the diff cannot recover this by itself and used to read the upward shift
    # of every survivor as a modification.
    diff = diff_run(dataset_path, output_dataset_path,
                    params={"before_row_positions": [int(i) for i in df2.index]},
                    run_dir=run_dir)

    change_summary: Dict[str, Any] = {
        "method": method,
        "threshold": params.get("threshold", 92) if params.get("method") == "fuzzy" else None,
        "rows_before": rows_before,
        "rows_removed": rows_removed,
        "groups_merged": groups_merged,
    }
    if warning_msg:
        change_summary["warning"] = warning_msg

    result = {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
        "change_summary": change_summary,
    }
    if params.get("version_label"):  # run by the executor: feed the row map
        kept = [int(i) for i in df2.index]
        if groups is None:
            subset = params.get("subset")
            frame = _identical_texts(compare, raw) if params.get("raw_text_compare") else df
            groups = _duplicate_of(frame, subset, kept)
            match = "subset" if subset and not params.get("raw_text_compare") else "exact"
        result["row_alignment"] = {"kept": kept, "reason": "duplicate",
                                   "match": match, "duplicate_of": groups}
    return result
