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

Usage:
    python -m mcp_server.mcp_app          # stdio transport (default)
    mcp dev mcp_server/mcp_app.py         # MCP Inspector for debugging
"""
from __future__ import annotations

import json
import logging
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


# ===================================================================
# Helpers
# ===================================================================

def _default_run_dir(label: str = "mcp") -> str:
    run_id = f"run_{label}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = str(Path("artifacts/runs") / run_id)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return run_dir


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
# TB0.5 v1 minimal cleaning control contract (quality_contract_version="1").
# Frozen in ECOSYSTEM_INTEGRATION_PLAN.md Appendix B — do not change these
# judgments under the same version string; bump the version instead (硬约束 7).
#
# has_critical_issues (B.1) and validate_quality.passed (B.2) are defined as
# complements on the SAME three structural dimensions (B.0), so the MAEDA
# clean/re-profile loop is guaranteed to converge instead of spinning on a
# dimension the trigger never looked at. Outliers are deliberately excluded:
# without intent there is no way to tell a real revenue spike from a bad ID,
# and outlier handling is lossy — that risk call belongs to TB4, not v1.
# ---------------------------------------------------------------------------
_QUALITY_CONTRACT_VERSION = "1"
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


def _mean_null_ratio(profile: dict) -> float:
    null_ratios = [c.get("null_ratio", 0.0) for c in profile.get("columns", []) if isinstance(c, dict)]
    return sum(null_ratios) / len(null_ratios) if null_ratios else 0.0


def _duplicate_row_ratio(profile: dict) -> float:
    return float(profile.get("duplicates", {}).get("duplicate_row_ratio", 0.0))


def _has_critical_issues(profile: dict) -> bool:
    """TB0.5 v1 trigger — see Appendix B.1. Structural only, no intent."""
    if _mean_null_ratio(profile) > _HCI_MISSING_THRESHOLD:
        return True
    if _duplicate_row_ratio(profile) > _HCI_DUP_THRESHOLD:
        return True
    if any(issue in _HCI_SCHEMA_ISSUES for issue in _static_issues(profile)):
        return True
    return False


def _error_response(error: Exception) -> dict:
    """Standard error envelope so MAEDA always gets parseable JSON."""
    return {
        "error": True,
        "error_type": type(error).__name__,
        "message": str(error),
    }


def _ingest(dataset_path: str, run_dir: str) -> str:
    """Convert any supported format to CSV (pass-through for CSV)."""
    from mcp_server.tools._utils import ingest_dataset
    return ingest_dataset(dataset_path, output_dir=str(Path(run_dir) / "ingested"))


# ===================================================================
# MAEDA Tool 1: profile_dataset
# ===================================================================

@mcp.tool()
async def profile_dataset(dataset_path: str) -> dict:
    """Profile a dataset and detect data quality issues.

    Analyzes a dataset file and returns per-column statistics and
    a list of detected quality issues. Supports CSV, Excel, TSV,
    JSON, JSONL, and Parquet.

    Args:
        dataset_path: Absolute path to the dataset file.

    Returns:
        row_count: Number of rows.
        column_count: Number of columns.
        columns: List of per-column stats (name, dtype, null_pct, unique_count, sample_values).
        quality_issues: List of detected issue strings.
        duplicates: Duplicate row statistics.
        outliers: Outlier row statistics.
    """
    try:
        from mcp_server.tools.profiling import run as profiling_run

        run_dir = _default_run_dir("profile")
        csv_path = _ingest(dataset_path, run_dir)
        result = profiling_run(dataset_path=csv_path, params={}, run_dir=run_dir)
        profile = result.get("profile", result)

        # --- Reshape columns to MAEDA schema ---
        import pandas as pd
        df = pd.read_csv(csv_path)
        columns_out = []
        for col_info in profile.get("columns", []):
            name = col_info["name"]
            s = df[name] if name in df.columns else None
            columns_out.append({
                "name": name,
                "dtype": col_info.get("inferred_type", "unknown"),
                "null_pct": round(col_info.get("null_ratio", 0.0) * 100, 2),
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

        return {
            "row_count": profile.get("row_count", 0),
            "column_count": profile.get("column_count", 0),
            "columns": columns_out,
            "quality_issues": quality_issues,
            "duplicates": profile.get("duplicates", {}),
            "outliers": profile.get("outliers", {}),
            "report_path": result.get("report_path", ""),
            "has_critical_issues": _has_critical_issues(profile),
            "quality_contract_version": _QUALITY_CONTRACT_VERSION,
        }

    except Exception as e:
        logger.error("profile_dataset failed: %s", e, exc_info=True)
        return _error_response(e)


# ===================================================================
# MAEDA Tool 2: get_cleaning_plan
# ===================================================================

@mcp.tool()
async def get_cleaning_plan(
    dataset_path: str,
    planner_mode: str = "rule",
) -> dict:
    """Generate a cleaning plan for a dataset without executing it.

    Profiles the dataset, runs the planner (rule-based or LLM-driven),
    and returns a structured plan with steps, rationale, and estimated impact.

    Args:
        dataset_path: Absolute path to the dataset file.
        planner_mode: 'rule' for deterministic planner, 'llm' for LLM-driven.

    Returns:
        steps: List of planned cleaning operations, each with
               operation, target_column, rationale, and estimated_impact.
        plan_path: Path to the full plan JSON on disk.
    """
    try:
        from mcp_server.tools.profiling import run as profiling_run
        from agent.planner import CleaningPlanner
        from agent.skill_registry import SkillRegistry

        run_dir = _default_run_dir("plan")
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

        from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS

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

        # --- Save full plan ---
        plan_path = Path(run_dir) / "cleaning_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

        # --- Reshape to MAEDA schema ---
        MUTATING_TOOLS = {"normalize_schema", "handle_missing", "deduplicate", "handle_outliers"}
        steps_out = []
        for step in plan.get("steps", []):
            tool = step.get("mcp_tool", "")
            if tool not in MUTATING_TOOLS:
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

    Returns:
        cleaned_path: Path to the cleaned CSV file.
        changes_summary: Summary of all cleaning operations performed.
        rows_affected: Number of rows changed/removed.
    """
    try:
        from agent.runner import run_two_stage
        import pandas as pd

        # Parse preset plan if provided
        preset_plan = None
        if plan:
            try:
                preset_plan = json.loads(plan)
            except json.JSONDecodeError as exc:
                return _error_response(ValueError(f"plan must be valid JSON: {exc}"))

        run_id = f"run_mcp_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        run_root = str(Path("artifacts/runs") / run_id)

        summary = run_two_stage(
            dataset_path=dataset_path,
            run_root=run_root,
            planner_mode=planner_mode,
            max_rounds=max_rounds,
            preset_plan=preset_plan,
        )

        cleaned_path = summary.get("final_dataset_path", "")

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
        MUTATING_TOOLS = {
            "clean_strings", "coerce_types", "normalize_schema", "handle_missing",
            "normalize_dates", "deduplicate", "handle_outliers",
        }
        executed_steps = []
        try:
            if manifest_path and Path(manifest_path).exists():
                manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                run_log_stage2_path = manifest.get("run_log_stage2_path", "")
                if run_log_stage2_path and Path(run_log_stage2_path).exists():
                    run_log = json.loads(
                        Path(run_log_stage2_path).read_text(encoding="utf-8")
                    )
                    # Build a step_id -> mcp_tool map from the plan embedded in the run log
                    step_id_to_tool: dict = {}
                    plan_in_log = run_log.get("plan") or {}
                    for plan_step in plan_in_log.get("steps", []):
                        sid = plan_step.get("step_id", "")
                        tool = plan_step.get("mcp_tool", "")
                        if sid and tool:
                            step_id_to_tool[sid] = tool

                    for step in run_log.get("steps", []):
                        step_id = step.get("step_id", "")
                        status = step.get("status", "")

                        # Resolve operation name: prefer plan map, fall back to
                        # stripping the "step_" prefix from step_id
                        operation = step_id_to_tool.get(step_id, "")
                        if not operation:
                            operation = (
                                step_id[len("step_"):] if step_id.startswith("step_") else step_id
                            )

                        if operation not in MUTATING_TOOLS:
                            continue

                        if status == "succeeded":
                            executed_steps.append({
                                "operation": operation,
                                "status": "executed",
                                "rows_affected": 0,
                            })
                        elif status == "skipped":
                            entry: dict = {
                                "operation": operation,
                                "status": "skipped",
                            }
                            skip_reason = step.get("skip_reason")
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

        return {
            "cleaned_path": cleaned_path,
            "changes_summary": changes_summary,
            "rows_affected": rows_affected,
            "original_rows": original_rows,
            "cleaned_rows": cleaned_rows,
            "run_root": run_root,
            "manifest_path": manifest_path,
            "executed_steps": executed_steps,
        }

    except Exception as e:
        logger.error("clean_dataset failed: %s", e, exc_info=True)
        return _error_response(e)


# ===================================================================
# MAEDA Tool 4: validate_quality
# ===================================================================

@mcp.tool()
async def validate_quality(dataset_path: str) -> dict:
    """Validate data quality of a dataset and return a quality score.

    Profiles the dataset, computes quality metrics (missing ratio,
    duplicate ratio, outlier ratio), and returns a pass/fail verdict
    with a 0-1 score and a list of remaining issues.

    Args:
        dataset_path: Absolute path to the dataset file.

    Returns:
        passed: True iff none of the TB0.5 v1 structural criteria (mean
            null ratio, duplicate ratio, schema/type issues — see
            has_critical_issues) are met. Complements profile_dataset's
            has_critical_issues on the same dimensions (Appendix B.0/B.2).
        score: Overall quality score (0.0 to 1.0), diagnostic only —
            no longer gates passed.
        issues: List of remaining quality issue descriptions.
        quality_contract_version: "1".
    """
    try:
        from mcp_server.tools.profiling import run as profiling_run
        import pandas as pd

        run_dir = _default_run_dir("validate_quality")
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
        passed = not _has_critical_issues(profile)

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
        numeric_strategy: Strategy for numeric columns: median, mean, or zero.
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
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> dict:
    """Clip extreme values in numeric columns using quantile bounds.

    Args:
        dataset_path: Path to the dataset CSV.
        run_dir: Directory for artifacts. Auto-generated if empty.
        skip_columns: Numeric columns to NOT clip (e.g. IDs, revenue).
        columns: Specific columns to clip. Empty = all numeric columns.
        lower_q: Lower quantile for clipping (default 0.01).
        upper_q: Upper quantile for clipping (default 0.99).
    """
    try:
        from mcp_server.tools.handle_outliers import run
        run_dir = run_dir or _default_run_dir("outliers")
        params: dict[str, Any] = {"skip_columns": skip_columns or [], "lower_q": lower_q, "upper_q": upper_q}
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
