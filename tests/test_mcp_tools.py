# tests/test_mcp_tools.py
"""
Integration tests for the 4 MAEDA-facing MCP tools.

Tests run synchronously via asyncio.run() — no pytest-asyncio needed.
Each test creates its own temp dir so runs are fully isolated.
"""
from __future__ import annotations

import asyncio
import json
import pandas as pd
import pytest
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _make_dirty_csv(tmp_path: Path) -> str:
    """Write a CSV with missing values, duplicates, and outliers."""
    df = pd.DataFrame({
        "Name": ["Alice", "Bob", "Carol", "Bob", None],   # 1 null, 1 duplicate
        "Age":  [25, 30, 28, 30, 999],                    # 999 = outlier
        "Score": [88.5, 92.0, None, 92.0, 76.3],          # 1 null
    })
    path = tmp_path / "dirty.csv"
    df.to_csv(path, index=False)
    return str(path)


def _make_clean_csv(tmp_path: Path) -> str:
    """Write a reasonably clean CSV."""
    df = pd.DataFrame({
        "name":  ["alice", "bob", "carol"],
        "age":   [25, 30, 28],
        "score": [88.5, 92.0, 76.3],
    })
    path = tmp_path / "clean.csv"
    df.to_csv(path, index=False)
    return str(path)


def _make_outlier_only_csv(tmp_path: Path) -> str:
    """Clean names, no nulls, no duplicates — but one extreme numeric outlier.

    Used to prove B.1: outliers are NOT a has_critical_issues trigger in v1.
    """
    df = pd.DataFrame({
        "id":      list(range(1, 11)),
        "revenue": [100, 105, 98, 102, 97, 101, 99, 103, 100, 100000],
    })
    path = tmp_path / "outlier_only.csv"
    df.to_csv(path, index=False)
    return str(path)


# ---------------------------------------------------------------------------
# Import tools (done lazily inside each test to avoid import-time side effects)
# ---------------------------------------------------------------------------

def _import_tools():
    from mcp_server.mcp_app import (
        profile_dataset,
        get_cleaning_plan,
        clean_dataset,
        validate_quality,
    )
    return profile_dataset, get_cleaning_plan, clean_dataset, validate_quality


# ===========================================================================
# Tool 1: profile_dataset
# ===========================================================================

class TestProfileDataset:

    def test_returns_required_keys(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))

        assert "error" not in result, result
        for key in (
            "row_count", "column_count", "columns", "quality_issues", "duplicates",
            "outliers", "has_critical_issues", "quality_contract_version",
        ):
            assert key in result, f"Missing key: {key}"

    def test_row_count(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["row_count"] == 5

    def test_column_count(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["column_count"] == 3

    def test_columns_have_maeda_schema(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        for col in result["columns"]:
            assert "name" in col
            assert "dtype" in col
            assert "null_pct" in col
            assert "unique_count" in col
            assert "sample_values" in col

    def test_null_pct_is_percentage_not_ratio(self, tmp_path):
        """null_pct must be in [0, 100], not [0, 1]."""
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        for col in result["columns"]:
            assert 0.0 <= col["null_pct"] <= 100.0, (
                f"Column {col['name']} null_pct={col['null_pct']} out of range"
            )

    def test_quality_issues_is_list(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert isinstance(result["quality_issues"], list)

    def test_nonexistent_file_returns_error(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        result = _run(profile_dataset("/nonexistent/path/data.csv"))
        assert result.get("error") is True
        assert "error_type" in result
        assert "message" in result

    def test_quality_contract_version(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["quality_contract_version"] == "2"

    def test_has_critical_issues_true_for_dirty_dataset(self, tmp_path):
        """dirty.csv has >10% mean null and a duplicate row — must trigger (Appendix B.1)."""
        profile_dataset, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["has_critical_issues"] is True

    def test_has_critical_issues_false_for_clean_dataset(self, tmp_path):
        profile_dataset, *_ = _import_tools()
        csv = _make_clean_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["has_critical_issues"] is False

    def test_outliers_do_not_trigger_has_critical_issues(self, tmp_path):
        """Per Appendix B.1, outliers are explicitly NOT a v1 trigger dimension."""
        profile_dataset, *_ = _import_tools()
        csv = _make_outlier_only_csv(tmp_path)
        result = _run(profile_dataset(csv))
        assert result["has_critical_issues"] is False


# ===========================================================================
# Tool 2: get_cleaning_plan
# ===========================================================================

class TestGetCleaningPlan:

    def test_returns_required_keys(self, tmp_path):
        _, get_cleaning_plan, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(get_cleaning_plan(csv))

        assert "error" not in result, result
        assert "steps" in result
        assert "plan_path" in result
        assert isinstance(result["steps"], list)

    def test_steps_have_maeda_schema(self, tmp_path):
        _, get_cleaning_plan, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(get_cleaning_plan(csv))

        for step in result["steps"]:
            assert "operation" in step
            assert "target_column" in step
            assert "rationale" in step
            assert "estimated_impact" in step
            assert "confidence" in step["estimated_impact"]

    def test_steps_only_mutating_tools(self, tmp_path):
        """Steps must contain only cleaning operations, not profiling/report tools."""
        _, get_cleaning_plan, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(get_cleaning_plan(csv))

        MUTATING = {"normalize_schema", "handle_missing", "deduplicate", "handle_outliers"}
        for step in result["steps"]:
            assert step["operation"] in MUTATING, (
                f"Non-mutating tool in MAEDA plan: {step['operation']}"
            )

    def test_plan_path_written_to_disk(self, tmp_path):
        _, get_cleaning_plan, *_ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(get_cleaning_plan(csv))
        assert Path(result["plan_path"]).exists()

    def test_nonexistent_file_returns_error(self, tmp_path):
        _, get_cleaning_plan, *_ = _import_tools()
        result = _run(get_cleaning_plan("/nonexistent/data.csv"))
        assert result.get("error") is True


# ===========================================================================
# Tool 3: clean_dataset
# ===========================================================================

class TestCleanDataset:

    def test_returns_required_keys(self, tmp_path):
        *_, clean_dataset, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))

        assert "error" not in result, result
        for key in ("cleaned_path", "changes_summary", "rows_affected", "original_rows", "cleaned_rows"):
            assert key in result, f"Missing key: {key}"

    def test_cleaned_file_exists(self, tmp_path):
        *_, clean_dataset, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        assert Path(result["cleaned_path"]).exists()

    def test_cleaned_file_is_readable_csv(self, tmp_path):
        *_, clean_dataset, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        df = pd.read_csv(result["cleaned_path"])
        assert len(df) > 0

    def test_row_counts_are_consistent(self, tmp_path):
        *_, clean_dataset, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv))
        cleaned_actual = len(pd.read_csv(result["cleaned_path"]))
        assert result["cleaned_rows"] == cleaned_actual

    def test_invalid_plan_json_returns_error(self, tmp_path):
        """Passing malformed JSON as plan should return error envelope, not crash."""
        *_, clean_dataset, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(clean_dataset(csv, plan="{not valid json"))
        assert result.get("error") is True
        assert "JSON" in result["message"]

    def test_preset_plan_is_used(self, tmp_path):
        """get_cleaning_plan → clean_dataset(plan=...) flow: the plan must be accepted."""
        _, get_cleaning_plan, clean_dataset, _ = _import_tools()
        csv = _make_dirty_csv(tmp_path)

        # Step 1: get a plan
        plan_result = _run(get_cleaning_plan(csv))
        assert "error" not in plan_result, plan_result
        plan_path = plan_result["plan_path"]
        full_plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        plan_json = json.dumps(full_plan)

        # Step 2: execute with that plan
        clean_result = _run(clean_dataset(csv, plan=plan_json))
        assert "error" not in clean_result, clean_result
        assert Path(clean_result["cleaned_path"]).exists()

    def test_nonexistent_file_returns_error(self, tmp_path):
        *_, clean_dataset, _ = _import_tools()
        result = _run(clean_dataset("/nonexistent/data.csv"))
        assert result.get("error") is True


# ===========================================================================
# Tool 4: validate_quality
# ===========================================================================

class TestValidateQuality:

    def test_returns_required_keys(self, tmp_path):
        *_, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(validate_quality(csv))

        assert "error" not in result, result
        for key in ("passed", "score", "issues", "details", "quality_contract_version"):
            assert key in result, f"Missing key: {key}"

    def test_score_in_range(self, tmp_path):
        *_, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(validate_quality(csv))
        assert 0.0 <= result["score"] <= 1.0

    def test_quality_contract_version(self, tmp_path):
        *_, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(validate_quality(csv))
        assert result["quality_contract_version"] == "2"

    def test_passed_complements_has_critical_issues(self, tmp_path):
        """Appendix B.0/B.2: passed must be the complement of has_critical_issues
        on the same file and same three structural dimensions — not tied to score."""
        profile_dataset, _, _, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        profile_result = _run(profile_dataset(csv))
        validate_result = _run(validate_quality(csv))
        assert validate_result["passed"] == (not profile_result["has_critical_issues"])

    def test_passed_true_despite_low_score_from_outliers(self, tmp_path):
        """A dataset with only an outlier problem must pass (B.1 excludes outliers),
        even though the diagnostic `score` (which still includes outlier_score) is low."""
        *_, validate_quality = _import_tools()
        csv = _make_outlier_only_csv(tmp_path)
        result = _run(validate_quality(csv))
        assert result["passed"] is True

    def test_clean_dataset_scores_higher(self, tmp_path):
        """A clean dataset should score higher than a dirty one."""
        *_, validate_quality = _import_tools()
        dirty = _make_dirty_csv(tmp_path)
        clean = _make_clean_csv(tmp_path)
        dirty_result = _run(validate_quality(dirty))
        clean_result = _run(validate_quality(clean))
        assert clean_result["score"] >= dirty_result["score"]

    def test_issues_is_list_of_strings(self, tmp_path):
        *_, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(validate_quality(csv))
        assert isinstance(result["issues"], list)
        for item in result["issues"]:
            assert isinstance(item, str)

    def test_details_has_sub_scores(self, tmp_path):
        *_, validate_quality = _import_tools()
        csv = _make_dirty_csv(tmp_path)
        result = _run(validate_quality(csv))
        details = result["details"]
        for key in ("missing_score", "duplicate_score", "outlier_score", "schema_score"):
            assert key in details, f"Missing detail key: {key}"
            assert 0.0 <= details[key] <= 1.0

    def test_nonexistent_file_returns_error(self, tmp_path):
        *_, validate_quality = _import_tools()
        result = _run(validate_quality("/nonexistent/data.csv"))
        assert result.get("error") is True
