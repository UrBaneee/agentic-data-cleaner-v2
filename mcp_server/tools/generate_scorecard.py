# mcp_server/tools/generate_scorecard.py
from __future__ import annotations
from typing import Any, Dict, List, Optional
from pathlib import Path
import json


def _safe_get(d: dict, path: list[str], default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return cur if cur is not None else default


def _score01_improve(before: float, after: float) -> float:
    """
    Score in [0,1]: 1 = improved (after <= before), 0 = worse by >= 50% relative.
    Deterministic & simple.
    """
    if before <= 0:
        return 1.0 if after <= 0 else 0.5
    rel = (after - before) / max(before, 1e-9)  # positive means worse
    if rel <= 0:
        return 1.0
    if rel >= 0.5:
        return 0.0
    return 1.0 - (rel / 0.5)


def _score01_preserve(before: float, after: float) -> float:
    """
    Score in [0,1] for metrics where we want preservation (row count).
    1.0 = no loss, 0.0 = lost >= 20% of rows.
    """
    if before <= 0:
        return 1.0
    loss_ratio = max(before - after, 0) / before
    if loss_ratio <= 0:
        return 1.0
    if loss_ratio >= 0.2:
        return 0.0
    return 1.0 - (loss_ratio / 0.2)


def _build_column_index(profile: dict) -> Dict[str, dict]:
    """Build column name → column stats dict from profile."""
    return {
        c["name"]: c
        for c in (profile.get("columns") or [])
        if isinstance(c, dict) and "name" in c
    }


def _column_level_missing(before: dict, after: dict) -> Dict[str, Any]:
    """
    Per-column null_ratio comparison.
    Returns top improved, top worsened, and columns unchanged.
    """
    before_cols = _build_column_index(before)
    after_cols = _build_column_index(after)

    # After normalize_schema, column names change. Match by position as fallback.
    # But first try exact name match on after's column names.
    details: List[Dict[str, Any]] = []

    for name, a_col in after_cols.items():
        a_null = float(a_col.get("null_ratio", 0.0))
        # Try to find matching before column (name may differ due to rename)
        b_col = before_cols.get(name)
        if b_col:
            b_null = float(b_col.get("null_ratio", 0.0))
        else:
            # Column was renamed — skip for now (we can't reliably match)
            continue
        delta = round(a_null - b_null, 6)
        if abs(delta) < 1e-9:
            continue  # no change, don't include
        details.append({
            "column": name,
            "before_null_ratio": round(b_null, 6),
            "after_null_ratio": round(a_null, 6),
            "delta": delta,
        })

    # Sort: most improved first (most negative delta)
    details.sort(key=lambda x: x["delta"])

    improved = [d for d in details if d["delta"] < -1e-9]
    worsened = [d for d in details if d["delta"] > 1e-9]

    return {
        "columns_improved": len(improved),
        "columns_worsened": len(worsened),
        "top_improved": improved[:5],
        "top_worsened": worsened[-5:] if worsened else [],
    }


def _type_consistency(before: dict, after: dict) -> Dict[str, Any]:
    """
    Count columns with type_inconsistency (object dtype but looks_numeric).
    Improvement = fewer such columns after cleaning.
    """
    def count_inconsistent(profile: dict) -> int:
        return sum(
            1 for c in (profile.get("columns") or [])
            if isinstance(c, dict)
            and c.get("inferred_type") == "object"
            and c.get("looks_numeric", False)
        )

    before_count = count_inconsistent(before)
    after_count = count_inconsistent(after)
    return {
        "before": before_count,
        "after": after_count,
        "delta": after_count - before_count,
    }


def run(
    params: Optional[Dict[str, Any]] = None,
    run_dir: Optional[str] = None,
    inputs: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> Dict[str, Any]:
    params = params or {}
    inputs = inputs or {}
    rd = run_dir or params.get("run_dir") or inputs.get("run_dir")
    if not rd:
        raise ValueError("generate_scorecard missing run_dir")

    before_path = params.get("before_profile_path")
    after_path = params.get("after_profile_path")

    if not before_path or not Path(before_path).exists():
        raise FileNotFoundError(
            f"before_profile_path not found: {before_path}")
    if not after_path or not Path(after_path).exists():
        raise FileNotFoundError(f"after_profile_path not found: {after_path}")

    before = json.loads(Path(before_path).read_text(encoding="utf-8"))
    after = json.loads(Path(after_path).read_text(encoding="utf-8"))

    # ---- Metric 1: Missing data ratio (mean null_ratio across columns) ----
    def mean_null(profile: dict) -> float:
        cols = profile.get("columns") or []
        nulls = [float(c.get("null_ratio", 0.0))
                 for c in cols if isinstance(c, dict)]
        return sum(nulls) / len(nulls) if nulls else 0.0

    before_missing = mean_null(before)
    after_missing = mean_null(after)
    score_missing = _score01_improve(before_missing, after_missing)

    # ---- Metric 2: Duplicate row ratio ----
    before_dup = float(
        _safe_get(before, ["duplicates", "duplicate_row_ratio"], 0.0))
    after_dup = float(
        _safe_get(after, ["duplicates", "duplicate_row_ratio"], 0.0))
    score_dup = _score01_improve(before_dup, after_dup)

    # ---- Metric 3: Outlier row ratio ----
    before_out = float(
        _safe_get(before, ["outliers", "outlier_row_ratio"], 0.0))
    after_out = float(
        _safe_get(after, ["outliers", "outlier_row_ratio"], 0.0))
    score_out = _score01_improve(before_out, after_out)

    # ---- Metric 4 (NEW): Row count preservation ----
    before_rows = float(before.get("row_count", 0))
    after_rows = float(after.get("row_count", 0))
    score_rows = _score01_preserve(before_rows, after_rows)

    # ---- Diagnostic (NEW): Type consistency ----
    type_info = _type_consistency(before, after)

    # ---- Diagnostic (NEW): Column-level missing detail ----
    col_detail = _column_level_missing(before, after)

    # ---- Overall score (4 scored metrics) ----
    scored_metrics = [score_missing, score_dup, score_out, score_rows]
    overall = round(sum(scored_metrics) / len(scored_metrics), 4)

    payload = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "before_profile_path": str(before_path),
        "after_profile_path": str(after_path),
        "metrics": {
            "missing_mean_null_ratio": {
                "before": round(before_missing, 6),
                "after": round(after_missing, 6),
                "delta": round(after_missing - before_missing, 6),
                "score_0to1": round(score_missing, 4),
            },
            "duplicate_row_ratio": {
                "before": round(before_dup, 6),
                "after": round(after_dup, 6),
                "delta": round(after_dup - before_dup, 6),
                "score_0to1": round(score_dup, 4),
            },
            "outlier_row_ratio": {
                "before": round(before_out, 6),
                "after": round(after_out, 6),
                "delta": round(after_out - before_out, 6),
                "score_0to1": round(score_out, 4),
            },
            "row_count_preservation": {
                "before": int(before_rows),
                "after": int(after_rows),
                "rows_lost": int(max(before_rows - after_rows, 0)),
                "loss_ratio": round(
                    max(before_rows - after_rows, 0) / max(before_rows, 1), 6
                ),
                "score_0to1": round(score_rows, 4),
            },
        },
        "diagnostics": {
            "type_consistency": type_info,
            "column_level_missing": col_detail,
        },
        "overall_score_0to1": overall,
        "notes": [
            "Scores are deterministic and based on before→after improvement.",
            "overall_score = mean of 4 scored metrics (missing, duplicates, outliers, row_preservation).",
            "diagnostics.type_consistency: columns with object dtype but numeric content (lower = better).",
            "diagnostics.column_level_missing: per-column null_ratio changes (not scored, for review).",
        ],
    }

    out_path = Path(rd) / "reports" / "scorecard.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"scorecard_path": str(out_path), "scorecard": payload}
