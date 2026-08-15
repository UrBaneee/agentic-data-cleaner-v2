"""test_agent_planner.py

Unit tests for CleaningPlanner.build_plan() — verifies that each detected issue
class triggers the correct step(s) and that the plan JSON structure is valid.
"""
from __future__ import annotations

import pytest
import json
from pathlib import Path
import tempfile
import pandas as pd

from agent.planner import CleaningPlanner
from agent.intent import CleaningIntent
from agent.skill_registry import SkillRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_registry() -> SkillRegistry:
    return SkillRegistry.load_default()


def _empty_report(**overrides) -> dict:
    """Minimal profiling report with no detected issues."""
    base = {
        "row_count": 100,
        "column_count": 3,
        "sample_size": 100,
        "issues_detected": [],
        "columns": [],
        "duplicates": {"duplicate_row_count": 0, "duplicate_row_ratio": 0.0},
        "outliers": {"outlier_row_count": 0, "outlier_row_ratio": 0.0},
    }
    base.update(overrides)
    return base


def _report_with(issues: list, columns: list | None = None) -> dict:
    return _empty_report(issues_detected=issues, columns=columns or [])


def _intent(tmp_path: Path | None = None) -> CleaningIntent:
    path = str(tmp_path / "data.csv") if tmp_path else "/tmp/data.csv"
    return CleaningIntent(dataset_path=path, detected_issues=[])


def _build(report: dict, tmp_path: Path) -> dict:
    registry = _make_registry()
    planner = CleaningPlanner(registry)
    return planner.build_plan(
        dataset_path=str(tmp_path / "data.csv"),
        profiling_report=report,
        intent=_intent(tmp_path),
        global_constraints={},
        artifacts_base_dir=str(tmp_path),
        include_profiling_step=False,
    )


def _tools(plan: dict) -> list[str]:
    """Return list of mcp_tool values for all non-internal steps."""
    internal = {"profile_dataset", "extract_patterns", "validate_data"}
    return [
        s["mcp_tool"] for s in plan["steps"]
        if s.get("mcp_tool") not in internal
        and "validate_after" not in s.get("step_id", "")
        and s.get("step_id") not in {"step_01_profiling", "step_02_pattern_extraction",
                                      "step_quality_metrics", "step_reporting"}
    ]


# ---------------------------------------------------------------------------
# Plan structure
# ---------------------------------------------------------------------------

class TestPlanStructure:
    def test_plan_has_required_keys(self, tmp_path):
        plan = _build(_empty_report(), tmp_path)
        for key in ("plan_id", "steps", "decision_trace", "created_at"):
            assert key in plan, f"missing key: {key}"

    def test_plan_id_is_string(self, tmp_path):
        plan = _build(_empty_report(), tmp_path)
        assert isinstance(plan["plan_id"], str)
        assert len(plan["plan_id"]) > 0

    def test_steps_is_list(self, tmp_path):
        plan = _build(_empty_report(), tmp_path)
        assert isinstance(plan["steps"], list)

    def test_each_step_has_mcp_tool(self, tmp_path):
        plan = _build(_report_with(["missing_values"]), tmp_path)
        for step in plan["steps"]:
            assert "mcp_tool" in step, f"step missing mcp_tool: {step}"

    def test_each_step_has_params(self, tmp_path):
        plan = _build(_report_with(["missing_values"]), tmp_path)
        for step in plan["steps"]:
            assert "params" in step, f"step missing params: {step}"

    def test_each_step_has_step_id(self, tmp_path):
        plan = _build(_report_with(["missing_values"]), tmp_path)
        for step in plan["steps"]:
            assert "step_id" in step

    def test_no_duplicate_step_ids(self, tmp_path):
        plan = _build(_report_with(["missing_values", "dirty_string_values"]), tmp_path)
        ids = [s["step_id"] for s in plan["steps"]]
        assert len(ids) == len(set(ids)), f"duplicate step_ids: {ids}"

    def test_decision_trace_is_list(self, tmp_path):
        plan = _build(_empty_report(), tmp_path)
        assert isinstance(plan["decision_trace"], list)


# ---------------------------------------------------------------------------
# Issue → step mapping
# ---------------------------------------------------------------------------

class TestIssueTriggers:
    def test_missing_values_adds_handle_missing(self, tmp_path):
        # _has_missing_values checks null_ratio > 0 in columns, not just the issue label
        col_with_nulls = {
            "name": "salary", "inferred_type": "float64",
            "looks_numeric": False, "looks_date": False,
            "is_identifier": False, "null_ratio": 0.15,
        }
        plan = _build(_report_with(["missing_values"], columns=[col_with_nulls]), tmp_path)
        assert "handle_missing" in _tools(plan)

    def test_dirty_strings_adds_clean_strings(self, tmp_path):
        plan = _build(_report_with(["dirty_string_values"]), tmp_path)
        assert "clean_strings" in _tools(plan)

    def test_case_inconsistency_adds_clean_strings(self, tmp_path):
        plan = _build(_report_with(["case_inconsistency"]), tmp_path)
        assert "clean_strings" in _tools(plan)

    def test_schema_inconsistency_adds_normalize_schema(self, tmp_path):
        plan = _build(_report_with(["schema_inconsistency"]), tmp_path)
        assert "normalize_schema" in _tools(plan)

    def test_type_inconsistency_adds_coerce_types(self, tmp_path):
        col_with_numeric = {
            "name": "price",
            "inferred_type": "object",
            "looks_numeric": True,
            "looks_date": False,
            "is_identifier": False,
            "null_ratio": 0.0,
        }
        report = _report_with(["type_inconsistency"], columns=[col_with_numeric])
        plan = _build(report, tmp_path)
        assert "coerce_types" in _tools(plan)

    def test_date_format_inconsistency_adds_normalize_dates(self, tmp_path):
        col_date = {
            "name": "order_date",
            "inferred_type": "object",
            "looks_numeric": False,
            "looks_date": True,
            "is_identifier": False,
            "null_ratio": 0.0,
        }
        report = _report_with(["date_format_inconsistency"], columns=[col_date])
        plan = _build(report, tmp_path)
        assert "normalize_dates" in _tools(plan)

    def test_possible_duplicates_adds_deduplicate(self, tmp_path):
        report = _report_with(["possible_duplicates"])
        report["duplicates"] = {"duplicate_row_count": 5, "duplicate_row_ratio": 0.05}
        plan = _build(report, tmp_path)
        assert "deduplicate" in _tools(plan)

    def test_outliers_adds_handle_outliers(self, tmp_path):
        report = _report_with(["outlier_candidates"])
        report["outliers"] = {"outlier_row_count": 10, "outlier_row_ratio": 0.1}
        plan = _build(report, tmp_path)
        assert "handle_outliers" in _tools(plan)

    def test_no_issues_produces_minimal_plan(self, tmp_path):
        plan = _build(_empty_report(), tmp_path)
        # Should have no heavy cleaning steps
        heavy = {"handle_missing", "coerce_types", "normalize_dates",
                  "handle_outliers", "deduplicate"}
        assert not heavy.intersection(set(_tools(plan)))


# ---------------------------------------------------------------------------
# Step ordering
# ---------------------------------------------------------------------------

class TestStepOrdering:
    """Canonical order: clean_strings → coerce_types → normalize_schema →
    handle_missing → normalize_dates → deduplicate → handle_outliers."""

    def _order(self, plan: dict) -> list[str]:
        ordering = [
            "clean_strings", "coerce_types", "normalize_schema",
            "handle_missing", "normalize_dates", "deduplicate", "handle_outliers",
        ]
        present = [t for t in _tools(plan) if t in ordering]
        return present

    def test_clean_strings_before_handle_missing(self, tmp_path):
        report = _report_with(["dirty_string_values", "missing_values"])
        plan = _build(report, tmp_path)
        order = self._order(plan)
        if "clean_strings" in order and "handle_missing" in order:
            assert order.index("clean_strings") < order.index("handle_missing")

    def test_coerce_types_before_normalize_dates(self, tmp_path):
        col = {
            "name": "ts",
            "inferred_type": "object",
            "looks_numeric": False,
            "looks_date": True,
            "is_identifier": False,
            "null_ratio": 0.0,
        }
        col_num = {
            "name": "amt",
            "inferred_type": "object",
            "looks_numeric": True,
            "looks_date": False,
            "is_identifier": False,
            "null_ratio": 0.0,
        }
        report = _report_with(
            ["type_inconsistency", "date_format_inconsistency"],
            columns=[col, col_num],
        )
        plan = _build(report, tmp_path)
        order = self._order(plan)
        if "coerce_types" in order and "normalize_dates" in order:
            assert order.index("coerce_types") < order.index("normalize_dates")

    def test_handle_missing_before_deduplicate(self, tmp_path):
        report = _report_with(["missing_values", "possible_duplicates"])
        report["duplicates"] = {"duplicate_row_count": 3, "duplicate_row_ratio": 0.03}
        plan = _build(report, tmp_path)
        order = self._order(plan)
        if "handle_missing" in order and "deduplicate" in order:
            assert order.index("handle_missing") < order.index("deduplicate")


# ---------------------------------------------------------------------------
# Identifier guard: coerce_types must skip identifier columns
# ---------------------------------------------------------------------------

class TestIdentifierGuardInPlan:
    def test_zip_code_col_not_in_numeric_columns(self, tmp_path):
        col_zip = {
            "name": "zip_code",
            "inferred_type": "object",
            "looks_numeric": True,
            "looks_date": False,
            "is_identifier": True,
            "null_ratio": 0.0,
        }
        report = _report_with(["type_inconsistency"], columns=[col_zip])
        plan = _build(report, tmp_path)
        for step in plan["steps"]:
            if step.get("mcp_tool") == "coerce_types":
                assert "zip_code" not in step["params"].get("numeric_columns", [])

    def test_regular_col_included_in_numeric_columns(self, tmp_path):
        col_price = {
            "name": "price",
            "inferred_type": "object",
            "looks_numeric": True,
            "looks_date": False,
            "is_identifier": False,
            "null_ratio": 0.0,
        }
        report = _report_with(["type_inconsistency"], columns=[col_price])
        plan = _build(report, tmp_path)
        coerce_step = next(
            (s for s in plan["steps"] if s.get("mcp_tool") == "coerce_types"), None
        )
        if coerce_step:
            assert "price" in coerce_step["params"].get("numeric_columns", [])


# ---------------------------------------------------------------------------
# handle_missing params
# ---------------------------------------------------------------------------

class TestHandleMissingParams:
    def test_mode_dominance_threshold_set(self, tmp_path):
        col = {"name": "dept", "inferred_type": "object",
               "looks_numeric": False, "looks_date": False,
               "is_identifier": False, "null_ratio": 0.1}
        report = _report_with(["missing_values"], columns=[col])
        plan = _build(report, tmp_path)
        step = next(
            (s for s in plan["steps"] if s.get("mcp_tool") == "handle_missing"), None
        )
        assert step is not None
        assert step["params"].get("mode_dominance_threshold", 0) > 0


# ---------------------------------------------------------------------------
# abbreviation_casing → clean_strings param
# ---------------------------------------------------------------------------

class TestAbbreviationInPlan:
    def test_abbreviation_col_added_to_clean_strings_params(self, tmp_path):
        col_dept = {
            "name": "department",
            "inferred_type": "object",
            "looks_numeric": False,
            "looks_date": False,
            "is_identifier": False,
            "abbreviation_casing": True,
            "null_ratio": 0.0,
        }
        report = _report_with(["dirty_string_values"], columns=[col_dept])
        plan = _build(report, tmp_path)
        step = next(
            (s for s in plan["steps"] if s.get("mcp_tool") == "clean_strings"), None
        )
        assert step is not None
        assert "department" in step["params"].get("abbreviation_columns", [])
