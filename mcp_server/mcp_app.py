# mcp_server/mcp_app.py
"""
Real MCP Server for Agentic Data Cleaner.

Exposes cleaning tools over the MCP protocol (JSON-RPC over stdio)
so that MAEDA, Claude Desktop, Cursor, or any MCP client can call them.

MAEDA-facing tools (4):
    profile_dataset   — profile a dataset
    get_cleaning_plan — generate a cleaning plan
    clean_dataset     — execute cleaning (optional plan)
    validate_quality  — quality gate scoring

Internal tools (5):
    normalize_schema, handle_missing, deduplicate,
    handle_outliers, extract_patterns

Startup convention (call protocol "1"):
    one server process per artifact_root; a formal service starts from its own
    work tree, so that cleaner_build reports commit and dirty.
    CLEANER_STRICT_RUN_ID=1       a repeated run_id replays or is refused
    CLEANER_NO_RULE_FALLBACK=1    a failed LLM plan is planning_failed

Usage:
    python -m mcp_server.mcp_app          # stdio transport (default)
    mcp dev mcp_server/mcp_app.py         # MCP Inspector for debugging
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import sys
import os
import traceback
import uuid
import time
from pathlib import Path
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Logging (stderr only — stdout is reserved for MCP JSON-RPC)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(name)s] %(message)s",
)
logger = logging.getLogger("data-cleaner-mcp")

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------
mcp = FastMCP("agentic-data-cleaner")

from agent.call_context import CURRENT, CallContext, PlanningFailed  # noqa: E402
from agent.contracts.constraints import CONSTRAINT_CONTRACT_VERSION  # noqa: E402
from agent.llm_planner import rule_fallback_allowed  # noqa: E402
from mcp_server import call_protocol  # noqa: E402


# ===================================================================
# Helpers
# ===================================================================

class InvalidRunIdError(ValueError):
    """run_id fails the safe-slug check (定案 #16) — rejected, not sanitized."""


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _run_dir_path(label: str, run_id: str = "", artifact_root: str = "") -> Path:
    """
    附录 D C3 / 定案 #16: MAEDA passes run_id + artifact_root so a whole
    pipeline run gets one independent, absolute-path artifact tree (needed
    for concurrent trial isolation, and so MAEDA has a stable place to look
    for output rather than parsing a relative path it can't resolve — the
    F1 bug: cleaned_path used to be relative to *this process's* CWD, not
    MAEDA's). Not passing run_id (CLI, direct tool calls, existing tests)
    keeps working exactly as before, just now returning an absolute path.

    run_id must be a safe slug — no path separators, no "..". Path-joining
    a string that can't contain "/" can't escape artifact_root, so this is
    the sole validation needed (rejecting is safer than silently sanitizing
    a caller-supplied identifier into something else).
    """
    if run_id:
        if not _RUN_ID_RE.match(run_id):
            raise InvalidRunIdError(
                f"run_id must match {_RUN_ID_RE.pattern!r} (letters, digits, "
                f"'_', '-' only — no path separators or '..'), got {run_id!r}"
            )
        root = Path(artifact_root).resolve() if artifact_root else (Path.cwd() / "artifacts" / "runs").resolve()
        run_dir = root / run_id
    else:
        auto_id = f"run_{label}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        run_dir = (Path.cwd() / "artifacts" / "runs" / auto_id).resolve()
    return run_dir


def _resolve_run_dir(label: str, run_id: str = "", artifact_root: str = "") -> str:
    run_dir = _run_dir_path(label, run_id, artifact_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    return str(run_dir)


def _default_run_dir(label: str = "mcp") -> str:
    """Internal tools (normalize_schema, handle_missing, ...) don't take
    run_id/artifact_root — MAEDA never calls them directly."""
    return _resolve_run_dir(label)


def _sha256_file(path: str) -> Optional[str]:
    """None if the file can't be read — caller must treat that as
    "unknown", never coerce it into a fake hash."""
    if not path:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _same_content(input_csv: str, output_path: str) -> bool:
    """S13: same columns in the same order, same rows, same text in every cell."""
    from mcp_server.tools._utils import read_raw
    return bool(output_path) and read_raw(input_csv).equals(read_raw(output_path))


def _file_size(path: str) -> Optional[int]:
    try:
        return Path(path).stat().st_size if path else None
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Absolute quality thresholds for validate_quality
# (same dimensions as generate_scorecard, but scored against absolute targets
#  rather than before→after improvement, because here there is no "before".)
# ---------------------------------------------------------------------------
_BAD_MISSING_THRESHOLD = 0.20   # avg null ratio ≥ 20% → score 0.0
_BAD_DUP_THRESHOLD = 0.10       # duplicate row ratio ≥ 10% → score 0.0
_BAD_OUTLIER_THRESHOLD = 0.50   # outlier row ratio ≥ 50% → score 0.0


def _score_absolute(value: float, bad_threshold: float) -> float:
    """Linear score from 1.0 (value=0, perfect) to 0.0 (value >= bad_threshold)."""
    return max(1.0 - value / max(bad_threshold, 1e-9), 0.0)


# ---------------------------------------------------------------------------
# Quality control contract — TB0.5 v1 (Appendix B) extended to v2 (Appendix
# U.4) for intent-aware, dual-scope judgments. Do not change judgments under
# an existing version string; bump the version instead (硬约束 7).
#
# has_critical_issues / validate_quality.passed are complements on the SAME
# structural dimensions (B.0), so the MAEDA clean/re-profile loop converges
# instead of spinning on a dimension the trigger never looked at. v2 adds a
# second "required" scope (the intent's column_scope) alongside the existing
# "all" scope (U.4.1) — same three dimensions, same complement rule, just
# evaluated twice. When intent is absent, required degenerates to all and
# the result is byte-for-byte what v1 produced (U.4.2) — this equivalence
# is load-bearing (see test_v2_equals_v1_when_intent_absent) and is why
# quality_contract_version can jump "1"→"2" with no coexistence period.
#
# Outliers are deliberately excluded from both scopes: without intent there
# is no way to tell a real revenue spike from a bad ID, and outlier handling
# is lossy — that risk call lives in the U.5 risk tiers, not here.
# ---------------------------------------------------------------------------
_QUALITY_CONTRACT_VERSION = "2"

# clean_dataset's execution contract (V2 2.7 #27, H1-H14). A new
# execution_status or skip_reason value, or a new state, bumps it (H11). A
# response without the key is the old semantics.
_EXECUTION_CONTRACT_VERSION = "2"
# run-log step status -> execution_status; anything else is "unknown".
_EXECUTION_STATUS = {"succeeded": "executed", "skipped": "skipped", "failed": "failed"}
_HCI_MISSING_THRESHOLD = 0.10   # mean null ratio > this → critical (== missing_score < 0.5)
_HCI_DUP_THRESHOLD = 0.05       # duplicate row ratio > this → critical (== duplicate_score < 0.5)
_HCI_SCHEMA_ISSUES = {"schema_inconsistency", "type_inconsistency"}


def _static_issues(profile: dict) -> list:
    issues_raw = profile.get("issues_detected", {})
    if isinstance(issues_raw, dict):
        return list(issues_raw.get("static", []))
    if isinstance(issues_raw, list):
        return list(issues_raw)
    return []


def _mean_null_ratio(profile: dict, scope_columns: Optional[list] = None) -> float:
    """scope_columns=None means every column ('all' scope, and v1's only scope)."""
    cols = profile.get("columns", [])
    if scope_columns:
        wanted = set(scope_columns)
        cols = [c for c in cols if isinstance(c, dict) and c.get("name") in wanted]
    null_ratios = [c.get("null_ratio", 0.0) for c in cols if isinstance(c, dict)]
    return sum(null_ratios) / len(null_ratios) if null_ratios else 0.0


def _duplicate_row_ratio(profile: dict) -> float:
    """Table-level metric — identical value feeds both scopes (U.4.1)."""
    return float(profile.get("duplicates", {}).get("duplicate_row_ratio", 0.0))


def _structural_hit(profile: dict, scope_columns: Optional[list] = None) -> tuple[bool, list[str]]:
    """The one judgment function B.1/U.4.1 require both scopes to share.

    Returns (hit, dims) — dims lists which of missing/duplicate/schema fired.
    scope_columns=None is the 'all' scope; this is also v1's entire contract.
    """
    dims = []
    if _mean_null_ratio(profile, scope_columns) > _HCI_MISSING_THRESHOLD:
        dims.append("missing")
    if _duplicate_row_ratio(profile) > _HCI_DUP_THRESHOLD:
        dims.append("duplicate")
    if any(issue in _HCI_SCHEMA_ISSUES for issue in _static_issues(profile)):
        dims.append("schema")
    return (len(dims) > 0, dims)


def _has_critical_issues(profile: dict) -> bool:
    """v1-shape entry point, kept for internal reuse and v1 test coverage.
    Equivalent to the 'all' scope of _structural_hit — see U.4.2 equivalence."""
    return _structural_hit(profile, None)[0]


def _resolve_scope(intent: Optional[dict]) -> tuple[list[str], str]:
    """(required_columns, resolution_status) per U.4.2. Missing/malformed
    intent, or an intent with no column_scope.columns, both read as 'absent'
    regardless of what analysis.resolution_status literally says — an
    'absent' status with columns present (or vice versa) is a caller bug,
    and degrading safely to v1 behavior is the only sane response to it."""
    if not intent:
        return [], "absent"
    analysis = intent.get("analysis") or {}
    status = analysis.get("resolution_status", "absent")
    columns = list(((intent.get("column_scope") or {}).get("columns")) or [])
    if not columns:
        return [], "absent"
    return columns, status


def _scope_fingerprint(columns: list) -> str:
    """U.3 frozen algorithm — sha256 of the sorted column list, first 16 hex
    chars. Empty/absent scope hashes to a fixed constant, so 'nobody in this
    round passed intent' is itself a verifiable, consistent fingerprint."""
    payload = json.dumps(sorted(columns), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _quality_v2(profile: dict, intent: Optional[dict]) -> dict:
    """U.4: dual-scope has_critical_issues/passed + critical_basis.

    Kept as one function (not duplicated between profile_dataset and
    validate_quality) for the same reason B.0/U.4.1 insist on a single
    judgment function: two independent implementations are two independent
    chances to drift and reopen the space-they-space-differently loop bug
    TB0.5 exists to prevent.
    """
    required_columns, resolution_status = _resolve_scope(intent)
    all_hit, all_dims = _structural_hit(profile, None)

    if not required_columns:
        # absent scope degrades to 'all' — this is what makes v2 ≡ v1 (U.4.2)
        required_hit, required_dims = all_hit, all_dims
        scope_coverage = None
    else:
        required_hit, required_dims = _structural_hit(profile, required_columns)
        analysis = (intent or {}).get("analysis") or {}
        requested = len(analysis.get("resolved_columns") or []) + len(
            analysis.get("unresolved_mentions") or []
        )
        scope_coverage = {
            "requested": requested or len(required_columns),
            "resolved": len(required_columns),
            "status": resolution_status,
        }

    scope_hit = []
    if all_hit:
        scope_hit.append("all")
    if required_hit:
        scope_hit.append("required")

    details = {}
    if "missing" in all_dims:
        details["all.missing.mean_null_ratio"] = round(_mean_null_ratio(profile, None), 6)
    if "missing" in required_dims and required_columns:
        details["required.missing.mean_null_ratio"] = round(
            _mean_null_ratio(profile, required_columns), 6
        )

    critical_basis = {
        "scope_hit": scope_hit,
        "dimensions": {"all": all_dims, "required": required_dims},
        "details": details,
    }
    if scope_coverage is not None:
        critical_basis["scope_coverage"] = scope_coverage

    return {
        "has_critical_issues": all_hit or required_hit,
        "critical_basis": critical_basis,
        "scope_fingerprint": _scope_fingerprint(required_columns),
    }


def _error_response(error: Exception) -> dict:
    """Standard error envelope so MAEDA always gets parseable JSON."""
    from agent.contracts.constraints import InvalidConstraints
    from agent.enforcement import PermissionViolation

    coded = isinstance(error, (InvalidConstraints, PermissionViolation, PlanningFailed))
    response = {
        "error": True,
        "error_type": error.error_type if coded else type(error).__name__,
        "message": str(error),
    }
    if isinstance(error, PlanningFailed):
        response["reason"] = error.reason
    return response


def _gated(tool):
    """Run a blocking tool behind the serial gate. An error after a model call
    carries the usage and identity keys (S10)."""

    @functools.wraps(tool)
    async def wrapper(*args, **kwargs):
        def job():
            context = CallContext()
            token = CURRENT.set(context)
            try:
                result = tool(*args, **kwargs)
            finally:
                CURRENT.reset(token)
            if result.get("error") and (context.usage.calls
                                        or result.get("error_type") == "planning_failed"):
                result.update(call_protocol.server_identity(),
                              llm_usage=context.usage.as_dict())
            return result

        return await call_protocol.submit(job)

    return wrapper


def _check_constraints(dataset_path: str, intent: Optional[dict]) -> None:
    """K5: validate before anything is planned, run or written."""
    from agent.contracts.constraints import has_constraints, validate_constraints

    if not has_constraints(intent):
        return
    from mcp_server.tools._utils import _READERS, read_raw
    reader = _READERS.get(Path(dataset_path).suffix.lower())
    frame = reader(dataset_path) if reader else read_raw(dataset_path)
    validate_constraints(intent, [str(c) for c in frame.columns])


def _ingest(dataset_path: str, run_dir: str) -> str:
    """Convert any supported format to CSV (pass-through for CSV)."""
    from mcp_server.tools._utils import ingest_dataset
    return ingest_dataset(dataset_path, output_dir=str(Path(run_dir) / "ingested"))


# ---------------------------------------------------------------------------
# U.5/U.6: risk tiers, escalation rules, lineage.
#
# The mapping table lives in cleaner (P.4.1, MAEDA confirmed in 附录 P.8) —
# MAEDA only consumes risk_tier per step, it does not keep a second copy.
#
# Core rule from U.5: tiering decides "block or not"; disclosure is
# orthogonal and mandatory for every lossy op regardless of tier. A step
# that only trips rule 1 (target column is in the analysis' column_scope)
# stays lossy_reversible and still executes — it just gets escalated_by
# so MAEDA can point the caveat at that column (附录 U.7). Only rule 2
# (impact over threshold) or rule 3 (coerce_types silent NaN growth) — or
# the pre-existing confidence gate, rule 4 — push a step to high_risk and
# block it. This is deliberate: the earlier draft made rule 1 alone block,
# which meant the column an intent cares about most was the one most
# likely to end up stuck in needs_review — see 附录 R.2 for the deadlock
# that produced.
# ---------------------------------------------------------------------------
_SAFE_TOOLS = {"clean_strings", "normalize_schema", "normalize_dates"}
_LOSSY_RECOVERABLE_TOOLS = {
    "deduplicate", "remove_duplicates", "handle_outliers", "coerce_types", "handle_missing",
    "repair_magnitude",
}
_IMPACT_ROWS_REMOVED_THRESHOLD = 0.10   # rule 2
_IMPACT_CELLS_CHANGED_THRESHOLD = 0.20  # rule 2
_COERCE_NAN_INCREASE_THRESHOLD = 0.05   # rule 3


def _step_target_columns(tool: str, params: dict) -> Optional[list]:
    """Best-effort 'which columns does this step touch', for rule 1.
    None means whole-table (handle_missing/coerce_types with no explicit
    column list touch every non-skipped column, so they always count as
    hitting the scope if the scope is non-empty)."""
    if tool == "handle_outliers":
        cols = params.get("columns")
        return list(cols) if cols else None
    if tool in ("deduplicate", "remove_duplicates"):
        subset = params.get("subset")
        return list(subset) if subset else None
    if tool == "coerce_types":
        cols = params.get("numeric_columns")
        return list(cols) if cols else None
    return None


def _impact_from_diff(diff: Optional[dict]) -> dict:
    """附录 CF.5 — the impact numbers for ONE step, read off the diff that
    mcp_server/tools/generate_diff.py::_build_changes already wrote.

    The first three keys are U.6's frozen lineage impact and keep their exact
    meaning. The rest are the additive extension CF.5 asked for (U.11: adding
    keys is not a breaking change): `rows_added` and the column-level changes
    were always computed by _build_changes and simply never surfaced.

    `columns_changed` is a LOWER BOUND: _build_changes caps each step's
    `columns_with_changes` list at _MAX_COLUMNS_WITH_CHANGES (10), so a step
    that touched more than ten columns reports ten here.

    A missing/unreadable diff yields the all-zero shape, exactly as before.

    Two properties inherited from _build_changes that a caller must know:
    (a) `rows_modified` / `cells_changed` count only rows that _build_changes
    could pair up between the two files. Row-dropping tools declare that
    pairing explicitly, so it is exact for them (附录 CT.7 corrected the old
    index-based alignment, under which every survivor of a row-removing step
    shifted up and read as "modified"); for an undeclared row-count change it
    is inferred from content and can mispair inside a block that both drops
    and edits rows. `changes.row_alignment` says which of the three was used;
    (b) a pure column RENAME (normalize_schema) shows up as
    columns_added + columns_removed, not as a rename.
    """
    changes = (diff or {}).get("changes") or {}
    columns_with_changes = changes.get("columns_with_changes") or []
    return {
        "rows_removed": changes.get("rows_removed", 0),
        "rows_modified": changes.get("rows_modified", 0),
        "cells_changed": changes.get("cells_changed", 0),
        "rows_added": changes.get("rows_added", 0),
        "columns_changed": len(columns_with_changes),
        "columns_added": list((diff or {}).get("columns_added") or []),
        "columns_removed": list((diff or {}).get("columns_removed") or []),
    }


def _rows_affected_from_diff(diff: Optional[dict]) -> int:
    """Per-step counterpart of the top-level `rows_affected`, using the SAME
    definition (|row-count delta|) so the two never mean different things
    under the same name (硬约束 7). 0 when the step produced no diff."""
    row_count = (diff or {}).get("row_count") or {}
    before, after = row_count.get("before"), row_count.get("after")
    if before is None or after is None:
        return 0
    try:
        return abs(int(after) - int(before))
    except (TypeError, ValueError):
        return 0


def _aggregate_impact(
    diffs: list,
    *,
    rounds_counted: int,
    total_rounds: int,
) -> dict:
    """附录 CF.5 — the top-level cleaning-impact object.

    `rows_affected` is and stays `abs(original_rows - cleaned_rows)`; 硬约束 7
    forbids re-defining a frozen name, and CG.4 settled the fix as "new
    fields, existing semantics untouched". That field is structurally blind
    to every operation that preserves the row count (imputation, string
    normalisation, type coercion) — it reports 0 no matter how many cells
    changed. This object is what a caller should read instead.

    Aggregation is a plain SUM over the steps of the run log this response
    was built from: a cell changed by two steps counts twice. It answers
    "how much cleaning work happened", not "net distance from the input".

    `rounds_counted` vs `total_rounds` is deliberately exposed rather than
    hidden: the manifest only points at the LAST round's stage-2 run log
    (agent/runner.py::_write_manifest), so on a multi-round run these numbers
    cover that round only. When the two disagree, the caller is looking at a
    partial count and knows it.
    """
    totals = {"rows_added": 0, "rows_removed": 0, "rows_modified": 0, "cells_changed": 0}
    columns_changed: set = set()
    columns_added: set = set()
    columns_removed: set = set()
    steps_with_diff = 0

    for diff in diffs:
        step = _impact_from_diff(diff)
        if any(step[k] for k in totals) or step["columns_added"] or step["columns_removed"]:
            steps_with_diff += 1
        for k in totals:
            totals[k] += int(step[k] or 0)
        changes = (diff or {}).get("changes") or {}
        for col in changes.get("columns_with_changes") or []:
            name = col.get("column")
            if name is not None:
                columns_changed.add(name)
        columns_added.update(step["columns_added"])
        columns_removed.update(step["columns_removed"])

    return {
        **totals,
        "columns_changed": len(columns_changed),
        "columns_changed_names": sorted(columns_changed),
        "columns_added": sorted(columns_added),
        "columns_removed": sorted(columns_removed),
        "steps_with_diff": steps_with_diff,
        "aggregation": "sum_over_steps",
        "rounds_counted": rounds_counted,
        "total_rounds": total_rounds,
    }


def _execution_status_for_step(status_info: dict) -> dict:
    """execution_status / skip_reason for one execution_plan step (H2-H4, H7).
    An empty status_info means no readable run record: "unknown"."""
    from agent.contracts.plan import SKIP_OTHER, SKIP_REASON_CODES

    status = _EXECUTION_STATUS.get(status_info.get("status"), "unknown")
    skip_reason = None
    if status == "skipped":
        code = status_info.get("skip_code")
        skip_reason = code if code in SKIP_REASON_CODES else SKIP_OTHER
    return {"execution_status": status, "skip_reason": skip_reason}


def _risk_tier_for_step(
    *,
    tool: str,
    params: dict,
    diff: Optional[dict],
    diff_path: Optional[str],
    scope_columns: list,
    confidence: Optional[float],
    step_status: str,
    skip_reason: Optional[str],
) -> dict:
    """U.5/U.6 — returns the lineage fields for one execution_plan step."""
    lossy = tool in _LOSSY_RECOVERABLE_TOOLS
    risk_tier = "lossy_reversible" if lossy else "safe"
    escalated_by: list = []

    impact = _impact_from_diff(diff)

    if lossy:
        target_cols = _step_target_columns(tool, params)
        touches_scope = bool(scope_columns) and (
            target_cols is None or bool(set(target_cols) & set(scope_columns))
        )
        if touches_scope:
            escalated_by.append("scope_hit")  # disclosure only — does not block alone

        row_count_before = ((diff or {}).get("row_count") or {}).get("before") or 0
        col_count_before = ((diff or {}).get("col_count") or {}).get("before") or 0
        rows_removed_ratio = (impact["rows_removed"] / row_count_before) if row_count_before else 0.0
        total_cells = row_count_before * col_count_before
        cells_changed_ratio = (impact["cells_changed"] / total_cells) if total_cells else 0.0
        if (
            rows_removed_ratio > _IMPACT_ROWS_REMOVED_THRESHOLD
            or cells_changed_ratio > _IMPACT_CELLS_CHANGED_THRESHOLD
        ):
            escalated_by.append("impact_threshold")

        if tool == "coerce_types":
            mr = (diff or {}).get("missing_ratio_avg") or {}
            nan_increase = float(mr.get("after", 0.0) or 0.0) - float(mr.get("before", 0.0) or 0.0)
            if nan_increase > _COERCE_NAN_INCREASE_THRESHOLD:
                escalated_by.append("nan_threshold")

        # 规则 1 与规则 2 同时命中时按规则 2 拦下 (U.5) — rule 2/3 win, rule 1 alone never blocks.
        if "impact_threshold" in escalated_by or "nan_threshold" in escalated_by:
            risk_tier = "high_risk"

    # Rule 4 — the confidence gate already ran upstream in agent/executor.py
    # and produced a needs_review event; this just reflects that outcome
    # into lineage. The step never executed, so impact stays all-zero.
    if step_status == "skipped" and (skip_reason or "").startswith("Confidence gate"):
        risk_tier = "high_risk"
        escalated_by.append("confidence_gate")

    return {
        "risk_tier": risk_tier,
        "escalated_by": escalated_by,
        "lossy": lossy,
        "reversible": lossy,  # every lossy tool here keeps prior version + diff
        "rollback_ref": diff_path if lossy else None,
        "impact": impact,
        "confidence": confidence,
    }


# ===================================================================
# MAEDA Tool 1: profile_dataset
# ===================================================================

@mcp.tool()
@_gated
def profile_dataset(
    dataset_path: str,
    run_id: str = "",
    artifact_root: str = "",
    intent: Optional[dict] = None,
) -> dict:
    """Profile a dataset and detect data quality issues.

    Analyzes a dataset file and returns per-column statistics and
    a list of detected quality issues. Supports CSV, Excel, TSV,
    JSON, JSONL, and Parquet.

    Args:
        dataset_path: Absolute path to the dataset file.
        run_id: Optional caller-supplied run identifier (定案 #16) — safe
            slug only (letters/digits/'_'/'-'), no path separators. Auto-generated
            if empty.
        artifact_root: Optional root directory run_id resolves under. Ignored
            if run_id is empty.
        intent: Optional TB3 intent payload (附录 U.2). When present its
            column_scope drives the 'required' scope in has_critical_issues
            (附录 U.4). Absent/None → identical to v1 behavior.

    Returns:
        row_count: Number of rows.
        column_count: Number of columns.
        columns: List of per-column stats (name, dtype, null_pct, unique_count, sample_values).
        column_stats: Per column name, the distribution summaries that apply
            (numeric_summary, low_frequency_values, format_mismatch).
        quality_issues: List of detected issue strings.
        duplicates: Duplicate row statistics.
        outliers: Outlier row statistics.
        has_critical_issues: True if either the 'all' or 'required' scope
            (附录 U.4.1) trips the structural judgment.
        critical_basis: which scope(s)/dimension(s) fired (附录 U.4.3).
        scope_fingerprint: hash of the intent's column_scope.columns
            (附录 U.3) — MAEDA must compare this across every call in the
            same cleaning round, including re-profile.
        quality_contract_version: "2".
    """
    try:
        from mcp_server.tools.column_stats import STATS_KEYS
        from mcp_server.tools.profiling import run as profiling_run

        _check_constraints(dataset_path, intent)
        run_dir = _resolve_run_dir("profile", run_id, artifact_root)
        csv_path = _ingest(dataset_path, run_dir)
        result = profiling_run(dataset_path=csv_path, params={}, run_dir=run_dir)
        profile = result.get("profile", result)

        # --- Reshape columns to MAEDA schema ---
        import pandas as pd
        from mcp_server.tools._utils import read_csv
        df = read_csv(csv_path)
        columns_out = []
        for col_info in profile.get("columns", []):
            name = col_info["name"]
            s = df[name] if name in df.columns else None
            columns_out.append({
                "name": name,
                "dtype": col_info.get("inferred_type", "unknown"),
                "null_pct": round(col_info.get("null_ratio", 0.0) * 100, 2),
                "null_ratio": col_info.get("null_ratio", 0.0),  # 0-1, unrounded (S17)
                "unique_count": int(s.nunique(dropna=True)) if s is not None else 0,
                "sample_values": col_info.get("example_values", []),
            })

        # --- Flatten quality_issues ---
        issues_raw = profile.get("issues_detected", [])
        if isinstance(issues_raw, dict):
            quality_issues = list(issues_raw.get("static", []))
            quality_issues.extend(issues_raw.get("patterns", []))
        elif isinstance(issues_raw, list):
            quality_issues = list(issues_raw)
        else:
            quality_issues = []

        quality = _quality_v2(profile, intent)
        column_stats = {
            c["name"]: {k: c[k] for k in STATS_KEYS if k in c}
            for c in profile.get("columns", []) if any(k in c for k in STATS_KEYS)
        }

        return {
            "row_count": profile.get("row_count", 0),
            "column_count": profile.get("column_count", 0),
            "columns": columns_out,
            "column_stats": column_stats,
            "quality_issues": quality_issues,
            "duplicates": profile.get("duplicates", {}),
            "outliers": profile.get("outliers", {}),
            "report_path": result.get("report_path", ""),
            "has_critical_issues": quality["has_critical_issues"],
            "critical_basis": quality["critical_basis"],
            "scope_fingerprint": quality["scope_fingerprint"],
            "quality_contract_version": _QUALITY_CONTRACT_VERSION,
        }

    except Exception as e:
        logger.error("profile_dataset failed: %s", e, exc_info=True)
        return _error_response(e)


# ===================================================================
# MAEDA Tool 2: get_cleaning_plan
# ===================================================================

@mcp.tool()
@_gated
def get_cleaning_plan(
    dataset_path: str,
    planner_mode: str = "rule",
    run_id: str = "",
    artifact_root: str = "",
) -> dict:
    """Generate a cleaning plan for a dataset without executing it.

    Profiles the dataset, runs the planner (rule-based or LLM-driven),
    and returns a structured plan with steps, rationale, and estimated impact.

    Args:
        dataset_path: Absolute path to the dataset file.
        planner_mode: 'rule' for deterministic planner, 'llm' for LLM-driven.
        run_id: Optional caller-supplied run identifier (定案 #16) — safe
            slug only, no path separators. Auto-generated if empty.
        artifact_root: Optional root directory run_id resolves under.

    Returns:
        steps: List of planned cleaning operations, each with
               operation, target_column, rationale, and estimated_impact.
        plan_path: Path to the full plan JSON on disk.
    """
    try:
        from mcp_server.tools.profiling import run as profiling_run
        from agent.planner import CleaningPlanner
        from agent.skill_registry import SkillRegistry

        run_dir = _resolve_run_dir("plan", run_id, artifact_root)
        csv_path = _ingest(dataset_path, run_dir)

        # --- Step 1: Profile ---
        prof_result = profiling_run(dataset_path=csv_path, params={}, run_dir=run_dir)
        profiling_report = prof_result.get("profile", prof_result)

        # --- Step 2: Plan ---
        skill_registry = SkillRegistry.load_default()
        mode = planner_mode or "rule"

        if mode == "llm":
            from agent.llm_planner import LLMPlanner
            planner = LLMPlanner(skill_registry)
        else:
            planner = CleaningPlanner(skill_registry)

        from agent.contracts.plan import (
            DATA_MUTATING_TOOLS,
            DEFAULT_GLOBAL_CONSTRAINTS,
            normalize_plan,
        )

        intent = {"dataset_path": csv_path, "detected_issues": []}
        global_constraints = DEFAULT_GLOBAL_CONSTRAINTS

        plan = planner.build_plan(
            dataset_path=csv_path,
            profiling_report=profiling_report,
            intent=intent,
            global_constraints=global_constraints,
            artifacts_base_dir=run_dir,
            include_profiling_step=False,
        )

        normalize_plan(plan)

        # --- Save full plan ---
        plan_path = Path(run_dir) / "cleaning_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

        # --- Reshape to MAEDA schema ---
        steps_out = []
        for step in plan.get("steps", []):
            tool = step.get("mcp_tool", "")
            if tool not in DATA_MUTATING_TOOLS:
                continue  # MAEDA only cares about cleaning operations

            decision = step.get("decision", {})
            effects = step.get("effects", {})
            params = step.get("params", {})

            # Determine target columns
            target_column = "all"
            if tool == "handle_missing":
                skip = params.get("skip_columns", [])
                target_column = f"all (skip: {skip})" if skip else "all"
            elif tool == "handle_outliers":
                skip = params.get("skip_columns", [])
                cols = params.get("columns", [])
                if cols:
                    target_column = ", ".join(cols)
                elif skip:
                    target_column = f"all numeric (skip: {skip})"
                else:
                    target_column = "all numeric"
            elif tool == "deduplicate":
                subset = params.get("subset", [])
                target_column = ", ".join(subset) if subset else "all (exact row match)"
            elif tool in ("coerce_types", "normalize_dates"):
                # Both only touch the columns they are given.
                cols = [*params.get("numeric_columns", []), *params.get("date_columns", [])]
                target_column = ", ".join(cols) if cols else "none"

            steps_out.append({
                "operation": tool,
                "target_column": target_column,
                "rationale": decision.get("why", ""),
                "estimated_impact": {
                    "confidence": decision.get("confidence", 0.0),
                    "risk_level": decision.get("risk_level", "medium"),
                    "produces_diff": effects.get("produces_diff", False),
                },
                "params": params,
            })

        return {
            "steps": steps_out,
            "plan_path": str(plan_path),
            "total_planned_steps": len(plan.get("steps", [])),
            "cleaning_steps": len(steps_out),
        }

    except Exception as e:
        logger.error("get_cleaning_plan failed: %s", e, exc_info=True)
        return _error_response(e)


# ===================================================================
# MAEDA Tool 3: clean_dataset
# ===================================================================

@mcp.tool()
async def clean_dataset(
    dataset_path: str,
    plan: str = "",
    planner_mode: str = "rule",
    max_rounds: int = 1,
    run_id: str = "",
    artifact_root: str = "",
    intent: Optional[dict] = None,
    planning_budget_s: Optional[float] = None,
) -> dict:
    """Run the full cleaning pipeline on a dataset.

    Give it a dirty dataset (CSV, Excel, TSV, JSON, JSONL, or Parquet)
    and it will profile, plan, and clean it automatically. Optionally
    pass a plan JSON string to use a specific plan.

    Args:
        dataset_path: Absolute path to the dataset file.
        plan: Optional plan JSON string (from get_cleaning_plan). If empty, auto-generates.
        planner_mode: 'rule' for deterministic planner, 'llm' for LLM-driven.
        max_rounds: Maximum cleaning rounds with auto-feedback (default 1).
        run_id: Optional caller-supplied run identifier (定案 #16) — safe
            slug only (letters/digits/'_'/'-'), no path separators. Every
            path in the response is absolute regardless of this — passing
            run_id just lets the caller predict/reuse the artifact location.
            Auto-generated if empty.
        artifact_root: Optional root directory run_id resolves under.
        intent: Optional TB3 intent payload (附录 U.2), same one MAEDA
            passed to profile_dataset this round — must match (附录 U.3,
            scope_fingerprint). Drives U.5's risk-tier column_scope check
            and (rule planner only, see 附录 R.4) is currently unused by
            the two intent stubs in agent/planner.py.
        planning_budget_s: Seconds, counted from receipt of the request, for
            LLM planning; each model call gets what is left as its timeout.
            <= 0 fails with planning_failed without calling the model. None
            means no budget. Ignored by rule planning.

    Returns:
        call_protocol_version: "1", with request_sha256, replayed,
            cleaner_build, planner_config_fingerprint, semantic_no_change,
            row_map ({path, sha256, kind}, or null when the rows cannot be
            told apart) and llm_usage. With CLEANER_STRICT_RUN_ID=1 a
            repeated run_id replays the stored response, or fails with
            run_in_progress, run_id_in_use or run_incomplete.
        cleaned_path: Absolute path to the cleaned CSV file.
        changes_summary: Summary of all cleaning operations performed.
        rows_affected: abs(original_rows - cleaned_rows) — row-count delta
            ONLY. It is 0 for any cleaning that preserves the row count
            (imputation, string normalisation, type coercion), so do not
            read it as "how much was cleaned". Meaning frozen (硬约束 7);
            read `impact` instead (附录 CF.5/CG.4).
        impact: {rows_added, rows_removed, rows_modified, cells_changed,
            columns_changed, columns_changed_names, columns_added,
            columns_removed, steps_with_diff, aggregation, rounds_counted,
            total_rounds} — summed over the executed steps' diffs. A cell
            changed by two steps counts twice (aggregation="sum_over_steps").
            rounds_counted < total_rounds means the count covers the last
            round only (see _aggregate_impact). Caveats inherited from the
            diff generator, both documented on _impact_from_diff: for
            row-removing steps rows_modified/cells_changed are inflated by
            index realignment (rows_removed stays exact), and a column
            rename appears as columns_added + columns_removed.
        needs_review: True if any step in this run needs manual review.
        executed_steps: per mutating step {operation, status, rows_affected,
            impact} — rows_affected/impact carry the same definitions as
            their top-level counterparts, scoped to that step.
        execution_contract_version: "2". Impact-based high_risk steps are
            executed and adopted, not blocked; every execution_plan step
            carries execution_status ("executed"/"skipped"/"failed"/
            "unknown") and skip_reason ("confidence_gate"/
            "dependency_not_met"/"other" when skipped, else null). Every step
            reads the current dataset version. execution_plan describes the
            last round only (max_rounds > 1).
        execution_plan: {plan_id, planner_mode_requested, planner_mode_used,
            planner_fallback_reason, steps[]} — the plan actually used,
            separate from changes_summary (results) and executed_steps
            (outcomes per step) — #17: these are three different concepts.
        input_sha256/output_sha256/output_bytes: self-computed content
            hashes so a caller can detect a no-op round without re-reading
            both files itself.
        scope_fingerprint: hash of intent's column_scope.columns (附录
            U.3) — must match the fingerprint from this round's
            profile_dataset/validate_quality calls, including re-profile.
    """
    received = time.monotonic()
    try:
        # Parse preset plan if provided
        preset_plan = None
        if plan:
            try:
                preset_plan = json.loads(plan)
            except json.JSONDecodeError as exc:
                return _error_response(ValueError(f"plan must be valid JSON: {exc}"))

        mode = planner_mode or os.getenv("PLANNER_MODE", "rule")
        run_root = _run_dir_path("mcp", run_id, artifact_root)
        if not Path(dataset_path).is_file():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        ids = call_protocol.request_identity(
            tool="clean_dataset", source_sha256=_sha256_file(dataset_path),
            dataset_path=dataset_path, plan=plan, planner_mode=mode,
            max_rounds=max_rounds, intent=intent,
            execution_contract_version=_EXECUTION_CONTRACT_VERSION)

        strict = bool(run_id) and call_protocol.strict_run_id()
        if strict:
            answered = call_protocol.lookup(run_root, ids, _sha256_file)
            if answered is not None:
                return answered
        if (mode == "llm" and preset_plan is None
                and planning_budget_s is not None and planning_budget_s <= 0):
            # refused before anything starts: no record is made
            return {**_error_response(PlanningFailed("budget_exhausted",
                                                     "no planning budget left")),
                    **ids, "llm_usage": CallContext().usage.as_dict()}
        _check_constraints(dataset_path, intent)
        # no await between the lookup and this entry
        release = call_protocol.register(run_root, ids["request_sha256"]) if strict else None

        def job() -> dict:
            run_root.mkdir(parents=True, exist_ok=True)
            call_protocol.write_status(run_root, "running", run_id, ids["request_sha256"])
            context = CallContext(
                None if planning_budget_s is None else received + planning_budget_s)
            token = CURRENT.set(context)
            try:
                response = _run_clean(dataset_path, preset_plan, mode, max_rounds,
                                      str(run_root), intent)
            except Exception as e:
                logger.error("clean_dataset failed: %s", e, exc_info=True)
                response = _error_response(e)
            finally:
                CURRENT.reset(token)
            usage = {**ids, "llm_usage": context.usage.as_dict()}
            response = {**response, **usage}
            try:
                call_protocol.commit(run_root, run_id, response)
            except (OSError, TypeError, ValueError) as e:  # the mark stays "running"
                logger.error("could not store the result: %s", e, exc_info=True)
                return {**_error_response(e), **usage}
            return response

        return await call_protocol.submit(job, release)

    except Exception as e:
        logger.error("clean_dataset failed: %s", e, exc_info=True)
        return _error_response(e)


def _run_clean(dataset_path: str, preset_plan: Optional[dict], planner_mode: str,
               max_rounds: int, run_root: str, intent: Optional[dict]) -> dict:
    """The cleaning pipeline itself, on the worker thread. Raises on failure."""
    from agent.contracts.plan import DATA_MUTATING_TOOLS
    from agent.runner import run_two_stage
    import pandas as pd

    scope_columns = _resolve_scope(intent)[0]

    summary = run_two_stage(
        dataset_path=dataset_path,
        run_root=run_root,
        planner_mode=planner_mode,
        max_rounds=max_rounds,
        preset_plan=preset_plan,
        intent=intent,
    )

    cleaned_path = summary.get("final_dataset_path", "")
    if cleaned_path:
        cleaned_path = str(Path(cleaned_path).resolve())

    # --- Compute rows_affected ---
    from mcp_server.tools._utils import ingest_dataset
    original_csv = ingest_dataset(
        dataset_path,
        output_dir=str(Path(run_root) / "tmp_ingest"),
    )
    try:
        original_rows = len(pd.read_csv(original_csv))
    except Exception:
        original_rows = 0
    try:
        cleaned_rows = len(pd.read_csv(cleaned_path)) if cleaned_path else 0
    except Exception:
        cleaned_rows = 0

    rows_affected = abs(original_rows - cleaned_rows)

    # --- Self-computed content hashes (定案 #16; cleaner has no other
    # source of truth for "did the output actually change") ---
    input_sha256 = _sha256_file(original_csv)
    output_sha256 = _sha256_file(cleaned_path)
    output_bytes = _file_size(cleaned_path)

    # --- Build changes_summary from scorecard + manifest ---
    changes_summary = {}
    manifest_path = summary.get("manifest_path", "")
    if manifest_path and Path(manifest_path).exists():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        scorecard_path = manifest.get("scorecard_path", "")
        if scorecard_path and Path(scorecard_path).exists():
            scorecard = json.loads(Path(scorecard_path).read_text(encoding="utf-8"))
            changes_summary["overall_score"] = scorecard.get("overall_score_0to1", None)
            changes_summary["metrics"] = scorecard.get("metrics", {})
        changes_summary["data_versions"] = manifest.get("data_versions", [])
        changes_summary["diff_paths"] = manifest.get("diff_paths", [])

    changes_summary["total_rounds"] = summary.get("total_rounds", 1)
    changes_summary["plan_steps"] = summary.get("plan2_steps_count", 0)
    changes_summary["needs_review_count"] = summary.get("needs_review_count", 0)

    # --- Extract executed_steps from run_log_stage2 ---
    executed_steps = []
    # step_id -> {"status", "skip_reason"}: feeds U.5 rule 4 (confidence
    # gate) below. step_id -> diff_path/diff content: feeds U.5/U.6's
    # impact numbers and rollback_ref. Populated from the same run_log
    # read as executed_steps, so one parse serves both.
    step_status_by_id: dict = {}
    diff_path_by_step: dict = {}
    diff_by_step: dict = {}
    # 附录 CF.5: 1 once a stage-2 run log has been parsed, 0 if none was
    # readable — feeds impact.rounds_counted so a caller can tell "no
    # impact" from "impact not measurable".
    rounds_counted = 0
    try:
        if manifest_path and Path(manifest_path).exists():
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            run_log_stage2_path = manifest.get("run_log_stage2_path", "")
            if run_log_stage2_path and Path(run_log_stage2_path).exists():
                run_log = json.loads(
                    Path(run_log_stage2_path).read_text(encoding="utf-8")
                )
                rounds_counted = 1
                # Build a step_id -> mcp_tool map from the plan embedded in the run log
                step_id_to_tool: dict = {}
                plan_in_log = run_log.get("plan") or {}
                for plan_step in plan_in_log.get("steps", []):
                    sid = plan_step.get("step_id", "")
                    tool = plan_step.get("mcp_tool", "")
                    if sid and tool:
                        step_id_to_tool[sid] = tool

                for d in run_log.get("diffs", []):
                    sid = d.get("step_id", "")
                    dp = d.get("diff_path", "")
                    if not sid or not dp:
                        continue
                    diff_path_by_step[sid] = dp
                    try:
                        diff_by_step[sid] = json.loads(Path(dp).read_text(encoding="utf-8"))
                    except Exception:
                        pass

                for step in run_log.get("steps", []):
                    step_id = step.get("step_id", "")
                    status = step.get("status", "")
                    skip_reason = step.get("skip_reason")
                    step_status_by_id[step_id] = {
                        "status": status,
                        "skip_reason": skip_reason,
                        "skip_code": step.get("skip_code"),
                    }

                    # Resolve operation name: prefer plan map, fall back to
                    # stripping the "step_" prefix from step_id
                    operation = step_id_to_tool.get(step_id, "")
                    if not operation:
                        operation = (
                            step_id[len("step_"):] if step_id.startswith("step_") else step_id
                        )

                    if operation not in DATA_MUTATING_TOOLS:
                        continue

                    if status == "succeeded":
                        step_diff = diff_by_step.get(step_id)
                        executed_steps.append({
                            "operation": operation,
                            "status": "executed",
                            # 附录 CF.5: this was hard-coded 0 — a field
                            # that could never report anything. Same
                            # definition as the top-level rows_affected
                            # (|row-count delta|), applied to this step's
                            # diff; still 0 when the step wrote no diff.
                            "rows_affected": _rows_affected_from_diff(step_diff),
                            "impact": _impact_from_diff(step_diff),
                        })
                    elif status == "skipped":
                        entry: dict = {
                            "operation": operation,
                            "status": "skipped",
                        }
                        if skip_reason:
                            entry["reason"] = skip_reason
                        executed_steps.append(entry)
                    elif status == "failed":
                        executed_steps.append({
                            "operation": operation,
                            "status": "failed",
                        })
    except Exception:
        executed_steps = []
        rounds_counted = 0

    # --- execution_plan: the plan actually used, #17's target-state
    # field, parallel to changes_summary (results) and executed_steps
    # (outcomes). Unlike executed_steps this is NOT filtered to
    # DATA_MUTATING_TOOLS -- it's meant as the full audit trail of what was
    # planned, profiling/report steps included. ---
    plan2 = summary.get("plan2") or {}
    execution_plan_steps = []
    for step in plan2.get("steps", []):
        sid = step.get("step_id")
        tool = step.get("mcp_tool")
        decision = step.get("decision") or {}
        confidence = decision.get("confidence")
        status_info = step_status_by_id.get(sid, {})

        lineage = _risk_tier_for_step(
            tool=tool,
            params=step.get("params") or {},
            diff=diff_by_step.get(sid),
            diff_path=diff_path_by_step.get(sid),
            scope_columns=scope_columns,
            confidence=confidence,
            step_status=status_info.get("status", ""),
            skip_reason=status_info.get("skip_reason"),
        )

        execution_plan_steps.append({
            "step_id": sid,
            "mcp_tool": tool,
            "rationale": decision.get("why"),
            "risk_level": decision.get("risk_level"),
            "confidence": confidence,
            "mutates_dataset": (step.get("effects") or {}).get("mutates_dataset", False),
            # K9 (2): only on a step the model did not ask for
            **({"added_by": "code"}
               if "added_by_code" in (decision.get("signals") or []) else {}),
            **({"skip_columns_ignored_by_code": decision["skip_columns_ignored_by_code"]}
               if decision.get("skip_columns_ignored_by_code") else {}),
            **lineage,
            **_execution_status_for_step(status_info),
        })

    execution_plan = {
        "plan_id": plan2.get("plan_id"),
        "planner_mode_requested": summary.get("planner_mode_requested", planner_mode),
        "planner_mode_used": summary.get("planner_mode_used"),
        "planner_fallback_reason": summary.get("planner_fallback_reason"),
        "steps": execution_plan_steps,
    }

    # 附录 CF.5 / CG.4: additive top-level impact. rows_affected keeps
    # its frozen meaning above; this is where a caller finds out what
    # actually changed inside the rows that stayed.
    impact = _aggregate_impact(
        list(diff_by_step.values()),
        rounds_counted=rounds_counted,
        total_rounds=int(changes_summary.get("total_rounds", 1) or 1),
    )

    response = {
        "execution_contract_version": _EXECUTION_CONTRACT_VERSION,
        "cleaned_path": cleaned_path,
        "changes_summary": changes_summary,
        "rows_affected": rows_affected,
        "impact": impact,
        "original_rows": original_rows,
        "cleaned_rows": cleaned_rows,
        "run_root": run_root,
        "manifest_path": manifest_path,
        "executed_steps": executed_steps,
        "needs_review": summary.get("needs_review_count", 0) > 0,
        "execution_plan": execution_plan,
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "output_bytes": output_bytes,
        "scope_fingerprint": _scope_fingerprint(scope_columns),
        "semantic_no_change": _same_content(original_csv, cleaned_path),
        "row_map": summary.get("row_map"),
    }
    if "constraint_enforcement" in summary:
        response["constraint_enforcement"] = summary["constraint_enforcement"]
    return response


# ===================================================================
# MAEDA Tool 4: validate_quality
# ===================================================================

@mcp.tool()
@_gated
def validate_quality(
    dataset_path: str,
    run_id: str = "",
    artifact_root: str = "",
    intent: Optional[dict] = None,
) -> dict:
    """Validate data quality of a dataset and return a quality score.

    Profiles the dataset, computes quality metrics (missing ratio,
    duplicate ratio, outlier ratio), and returns a pass/fail verdict
    with a 0-1 score and a list of remaining issues.

    Args:
        dataset_path: Absolute path to the dataset file.
        run_id: Optional caller-supplied run identifier (定案 #16) — safe
            slug only, no path separators. Auto-generated if empty.
        artifact_root: Optional root directory run_id resolves under.
        intent: Optional TB3 intent payload (附录 U.2), same contract as
            profile_dataset. MAEDA must pass the SAME intent it used for
            profile_dataset/clean_dataset this round — see scope_fingerprint.

    Returns:
        passed: True iff neither the 'all' nor 'required' scope (附录
            U.4.1) trips the structural judgment on the current file.
            Complements has_critical_issues on the same dimensions
            (Appendix B.0, extended by U.4.1).
        score: Overall quality score (0.0 to 1.0), diagnostic only —
            does not gate passed.
        issues: List of remaining quality issue descriptions.
        critical_basis: which scope(s)/dimension(s) still fire (附录 U.4.3).
        scope_fingerprint: hash of intent's column_scope.columns (附录 U.3).
        quality_contract_version: "2".
    """
    try:
        from mcp_server.tools.profiling import run as profiling_run
        import pandas as pd

        _check_constraints(dataset_path, intent)
        run_dir = _resolve_run_dir("validate_quality", run_id, artifact_root)
        csv_path = _ingest(dataset_path, run_dir)
        result = profiling_run(dataset_path=csv_path, params={}, run_dir=run_dir)
        profile = result.get("profile", result)

        # --- Compute quality sub-scores ---
        columns = profile.get("columns", [])
        null_ratios = [c.get("null_ratio", 0.0) for c in columns if isinstance(c, dict)]
        mean_null = sum(null_ratios) / len(null_ratios) if null_ratios else 0.0

        dup_info = profile.get("duplicates", {})
        dup_ratio = float(dup_info.get("duplicate_row_ratio", 0.0))

        outlier_info = profile.get("outliers", {})
        outlier_ratio = float(outlier_info.get("outlier_row_ratio", 0.0))

        # Score each dimension using documented thresholds (see _BAD_* constants above)
        missing_score = _score_absolute(mean_null, _BAD_MISSING_THRESHOLD)
        dup_score = _score_absolute(dup_ratio, _BAD_DUP_THRESHOLD)
        outlier_score = _score_absolute(outlier_ratio, _BAD_OUTLIER_THRESHOLD)

        # Schema check
        issues_raw = profile.get("issues_detected", {})
        static_issues = issues_raw.get("static", []) if isinstance(issues_raw, dict) else list(issues_raw)

        schema_score = 1.0
        if "schema_inconsistency" in static_issues:
            schema_score = 0.5
        if "type_inconsistency" in static_issues:
            schema_score -= 0.2
        schema_score = max(schema_score, 0.0)

        overall = round((missing_score + dup_score + outlier_score + schema_score) / 4, 4)
        quality = _quality_v2(profile, intent)
        passed = not quality["has_critical_issues"]

        # --- Build issues list ---
        issues = []
        if mean_null > 0.01:
            issues.append(f"Missing values: {mean_null*100:.1f}% average null ratio across columns")
        if dup_ratio > 0.0:
            issues.append(f"Duplicates: {dup_ratio*100:.1f}% duplicate rows")
        if outlier_ratio > 0.05:
            issues.append(f"Outliers: {outlier_ratio*100:.1f}% of rows contain outlier values")
        if "schema_inconsistency" in static_issues:
            issues.append("Schema: column names have spaces or inconsistent formatting")
        if "type_inconsistency" in static_issues:
            issues.append("Type: some object columns contain mostly numeric values")

        return {
            "passed": passed,
            "score": overall,
            "issues": issues,
            "critical_basis": quality["critical_basis"],
            "scope_fingerprint": quality["scope_fingerprint"],
            "quality_contract_version": _QUALITY_CONTRACT_VERSION,
            "details": {
                "missing_score": round(missing_score, 4),
                "duplicate_score": round(dup_score, 4),
                "outlier_score": round(outlier_score, 4),
                "schema_score": round(schema_score, 4),
                "mean_null_ratio": round(mean_null, 6),
                "duplicate_row_ratio": round(dup_ratio, 6),
                "outlier_row_ratio": round(outlier_ratio, 6),
            },
        }

    except Exception as e:
        logger.error("validate_quality failed: %s", e, exc_info=True)
        return _error_response(e)


# ===================================================================
# MAEDA Tool 5: health
# ===================================================================
#
# 定案 #6 / 附录 D C5: MAEDA needs a capability-discovery point instead of
# blindly requesting planner_mode="llm" and finding out only after a
# clean_dataset call whether it actually worked (F2). Supported formats
# list mirrors mcp_server/tools/_utils.py::_READERS plus the CSV pass-through.

_SUPPORTED_FORMATS = [".csv", ".tsv", ".tab", ".xlsx", ".xls", ".json", ".jsonl", ".ndjson", ".parquet"]


def _configured_llm_model() -> str:
    return os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")


def _llm_key_present(model: Optional[str] = None) -> bool:
    """Mirrors agent/llm_provider.py's own model-name -> env-var convention.
    Only reports presence — never returns the key itself."""
    model = model or _configured_llm_model()
    if "claude" in model or "anthropic" in model:
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    if "gpt" in model or "openai" in model:
        return bool(os.getenv("OPENAI_API_KEY"))
    # Other litellm-supported providers (Ollama, local models, ...) don't
    # follow this two-provider convention and may need no key at all —
    # treat as "nothing to check" rather than guessing wrong.
    return True


def _litellm_importable() -> bool:
    try:
        import litellm  # noqa: F401
        return True
    except ImportError:
        return False


def _planner_modes_available() -> list[str]:
    modes = ["rule"]
    if _litellm_importable() and _llm_key_present():
        modes.append("llm")
    return modes


@mcp.tool()
async def health() -> dict:
    """Report server status and capabilities MAEDA should check before
    relying on optional features (定案 #6) — e.g. don't request
    planner_mode="llm" unless "llm" appears in planner_modes_available.

    Returns:
        status: "ok" if the process is up and able to answer at all.
        quality_contract_version: matches profile_dataset/validate_quality's
            quality_contract_version field ("2", 附录 U.0).
        planner_modes_available: subset of ["rule", "llm"] actually usable
            right now — "llm" only appears if litellm is installed AND a
            matching API key is present.
        planner_mode_default: what clean_dataset/get_cleaning_plan use when
            the caller doesn't pass planner_mode explicitly.
        execution_contract_version: matches clean_dataset's field of the same
            name, so a caller can check it before any paid call.
        llm_model: configured LLM_MODEL (not validated against a live API call).
        llm_key_present: whether an API key matching llm_model's provider is
            set. The key itself is never returned.
        supported_formats: file extensions ingest_dataset() accepts.
    """
    return {
        "status": "ok",
        # K12: permission enforcement and the unit-price check are both in place
        "constraint_contract_version": CONSTRAINT_CONTRACT_VERSION,
        **call_protocol.server_identity(),
        "strict_run_id": call_protocol.strict_run_id(),
        "rule_fallback_allowed": rule_fallback_allowed(),  # S15
        "quality_contract_version": _QUALITY_CONTRACT_VERSION,
        "execution_contract_version": _EXECUTION_CONTRACT_VERSION,
        "planner_modes_available": _planner_modes_available(),
        "planner_mode_default": os.getenv("PLANNER_MODE", "rule"),
        "llm_model": _configured_llm_model(),
        "llm_key_present": _llm_key_present(),
        "supported_formats": _SUPPORTED_FORMATS,
    }


# ===================================================================
# Internal Tools (for power users / fine-grained control)
# ===================================================================

@mcp.tool()
async def normalize_schema(
    dataset_path: str,
    run_dir: str = "",
    rename_strategy: str = "snake_case",
) -> dict:
    """Normalize column names to clean snake_case.

    Handles emojis, camelCase, slashes, special characters, and
    inconsistent whitespace in column names.

    Args:
        dataset_path: Path to the dataset CSV.
        run_dir: Directory for artifacts. Auto-generated if empty.
        rename_strategy: Renaming strategy (currently only 'snake_case').
    """
    try:
        from mcp_server.tools.normalize_schema import run
        run_dir = run_dir or _default_run_dir("normalize")
        return run(dataset_path=dataset_path, params={"rename_strategy": rename_strategy}, run_dir=run_dir)
    except Exception as e:
        logger.error("normalize_schema failed: %s", e, exc_info=True)
        return _error_response(e)


@mcp.tool()
async def handle_missing(
    dataset_path: str,
    run_dir: str = "",
    skip_columns: list[str] | None = None,
    null_threshold: float = 1.0,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
) -> dict:
    """Fill missing values with configurable per-column strategies.

    Args:
        dataset_path: Path to the dataset CSV.
        run_dir: Directory for artifacts. Auto-generated if empty.
        skip_columns: Column names to leave untouched (nulls preserved).
        null_threshold: Auto-skip columns with null ratio above this (0-1).
        numeric_strategy: Strategy for numeric columns: median, mean, zero, or knn.
        categorical_strategy: Strategy for categorical columns: mode, empty, or encode_missing.
    """
    try:
        from mcp_server.tools.handle_missing import run
        run_dir = run_dir or _default_run_dir("missing")
        return run(
            dataset_path=dataset_path,
            params={
                "skip_columns": skip_columns or [],
                "null_threshold": null_threshold,
                "strategy": {"numeric": numeric_strategy, "categorical": categorical_strategy},
            },
            run_dir=run_dir,
        )
    except Exception as e:
        logger.error("handle_missing failed: %s", e, exc_info=True)
        return _error_response(e)


@mcp.tool()
async def deduplicate(
    dataset_path: str,
    run_dir: str = "",
    subset: list[str] | None = None,
) -> dict:
    """Remove duplicate rows from a dataset.

    Args:
        dataset_path: Path to the dataset CSV.
        run_dir: Directory for artifacts. Auto-generated if empty.
        subset: Column names to consider for deduplication. Empty = all columns.
    """
    try:
        from mcp_server.tools.deduplicate import run
        run_dir = run_dir or _default_run_dir("dedup")
        params = {"subset": subset} if subset else {}
        return run(dataset_path=dataset_path, params=params, run_dir=run_dir)
    except Exception as e:
        logger.error("deduplicate failed: %s", e, exc_info=True)
        return _error_response(e)


@mcp.tool()
async def handle_outliers(
    dataset_path: str,
    run_dir: str = "",
    skip_columns: list[str] | None = None,
    columns: list[str] | None = None,
    lower_q: float | None = None,
    upper_q: float | None = None,
    method: str = "iqr",
    iqr_multiplier: float | None = None,
) -> dict:
    """Clip extreme values in numeric columns (IQR bounds by default).

    Args:
        dataset_path: Path to the dataset CSV.
        run_dir: Directory for artifacts. Auto-generated if empty.
        skip_columns: Numeric columns to NOT clip (e.g. IDs, revenue).
        columns: Specific columns to clip. Empty = all numeric columns.
        lower_q: Lower quantile, only with method="quantile_clip" (default 0.01).
        upper_q: Upper quantile, only with method="quantile_clip" (default 0.99).
        method: "iqr" (default), "zscore" or "quantile_clip".
        iqr_multiplier: IQR multiplier, only with method="iqr" (>= 1.5, default 1.5).
    """
    try:
        from mcp_server.tools.handle_outliers import run
        run_dir = run_dir or _default_run_dir("outliers")
        params: dict[str, Any] = {"skip_columns": skip_columns or [], "method": method}
        for name, value in (("lower_q", lower_q), ("upper_q", upper_q),
                            ("iqr_multiplier", iqr_multiplier)):
            if value is not None:
                params[name] = value
        if columns:
            params["columns"] = columns
        return run(dataset_path=dataset_path, run_dir=run_dir, params=params)
    except Exception as e:
        logger.error("handle_outliers failed: %s", e, exc_info=True)
        return _error_response(e)


@mcp.tool()
async def extract_patterns(dataset_path: str, run_dir: str = "") -> dict:
    """Detect recurring dirty data patterns in a dataset.

    Args:
        dataset_path: Path to the dataset CSV.
        run_dir: Directory for artifacts. Auto-generated if empty.
    """
    try:
        from mcp_server.tools.extract_patterns import run
        run_dir = run_dir or _default_run_dir("patterns")
        return run(dataset_path=dataset_path, run_dir=run_dir, params={})
    except Exception as e:
        logger.error("extract_patterns failed: %s", e, exc_info=True)
        return _error_response(e)


def _validate_startup_config() -> None:
    """
    定案 #6: if the operator explicitly configured PLANNER_MODE=llm, fail
    fast here if llm mode won't actually work — rather than silently
    degrading every clean_dataset/get_cleaning_plan call to rule mode (F2)
    with no one finding out until they notice the plans look suspiciously
    generic. Not called at module import time (would break `from
    mcp_server.mcp_app import ...` in tests regardless of local env vars) —
    only from main(), i.e. actual process startup.
    """
    if os.getenv("PLANNER_MODE", "rule") != "llm":
        return
    if "llm" in _planner_modes_available():
        return
    reason = (
        "litellm is not installed" if not _litellm_importable()
        else f"no API key found for LLM_MODEL={_configured_llm_model()!r}"
    )
    logger.error(
        "PLANNER_MODE=llm is configured but unusable (%s). Refusing to "
        "start rather than silently degrading every clean_dataset call to "
        "rule mode without anyone noticing (定案 #6). Fix the environment "
        "or set PLANNER_MODE=rule.",
        reason,
    )
    raise SystemExit(1)


# ===================================================================
# Entry point
# ===================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Agentic Data Cleaner MCP Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Transport modes:
  stdio              For Claude Desktop / subprocess clients (default)
  http               For MAEDA and HTTP clients — serves POST /mcp on --port

Examples:
  python -m mcp_server.mcp_app                        # stdio (Claude Desktop)
  python -m mcp_server.mcp_app --transport http       # HTTP on port 8000
  python -m mcp_server.mcp_app --transport http --port 9000 --host 0.0.0.0
""",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport mode: 'stdio' for subprocess clients, 'http' for MAEDA/HTTP clients (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind when using HTTP transport (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on when using HTTP transport (default: 8000)",
    )
    args = parser.parse_args()

    # before the first request, so health and every response describe the
    # same configuration (S15)
    from dotenv import load_dotenv
    load_dotenv()

    _validate_startup_config()

    if args.transport == "http":
        # Apply host/port via settings before run() — FastMCP reads them at startup
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        logger.info(
            "Starting MCP server in HTTP mode — POST http://%s:%d/mcp",
            args.host,
            args.port,
        )
        # streamable-http: MAEDA posts JSON-RPC to /mcp
        mcp.run(transport="streamable-http")
    else:
        logger.info("Starting MCP server in stdio mode")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
