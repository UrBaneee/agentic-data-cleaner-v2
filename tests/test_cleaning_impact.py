# tests/test_cleaning_impact.py
"""
附录 CF.5 / CG.4 — cleaning impact metrics on the MCP surface.

CF.5 found that `clean_dataset`'s top-level `rows_affected` is
abs(original_rows - cleaned_rows) and therefore reports 0 for every cleaning
operation that preserves the row count, while `executed_steps[].rows_affected`
was hard-coded to 0. CG.4 settled the fix under 硬约束 7: ADD fields, leave
`rows_affected` semantics untouched.

These tests pin both halves of that decision: the old field must keep behaving
exactly as before, and the new `impact` object must report what it never could.

All runs use planner_mode="rule" — no LLM, no network, no cost.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd


def _run(coro):
    return asyncio.run(coro)


def _import_clean_dataset():
    from mcp_server.mcp_app import clean_dataset
    return clean_dataset


def _make_row_preserving_dirty_csv(tmp_path: Path) -> str:
    """Dirt that cleaning fixes WITHOUT adding or removing a single row:
    padded/mixed-case strings and one missing value. This is the exact case
    CF.5 says the old field is structurally blind to."""
    df = pd.DataFrame({
        "Customer Name": ["  Alice  ", "BOB", "carol ", "Dave", "eve"],
        "City": ["  NY", "LA  ", "sf", None, "NY  "],
        "Score": [88.5, 92.0, 76.3, 65.0, 71.2],
    })
    path = tmp_path / "row_preserving.csv"
    df.to_csv(path, index=False)
    return str(path)


def _make_duplicate_rows_csv(tmp_path: Path) -> str:
    df = pd.DataFrame({
        "name": ["alice", "bob", "bob", "bob", "carol"],
        "age": [25, 30, 30, 30, 28],
    })
    path = tmp_path / "dupes.csv"
    df.to_csv(path, index=False)
    return str(path)


# ===========================================================================
# The CF.5 headline case
# ===========================================================================

class TestRowPreservingCleaningIsVisible:

    def test_rows_affected_stays_zero_and_impact_reports_the_work(self, tmp_path):
        """Both halves in one assertion block, deliberately: `rows_affected`
        must NOT have been repurposed (硬约束 7), and `impact` must show the
        cleaning the old field cannot see. If someone ever 'fixes'
        rows_affected in place, the first assert fails and the review that
        CG.4 requires gets forced."""
        clean_dataset = _import_clean_dataset()
        csv = _make_row_preserving_dirty_csv(tmp_path)

        result = _run(clean_dataset(
            csv, planner_mode="rule", artifact_root=str(tmp_path / "art")
        ))
        assert "error" not in result, result

        assert result["original_rows"] == result["cleaned_rows"] == 5
        assert result["rows_affected"] == 0, (
            "rows_affected is frozen as |row-count delta| — changing it here "
            "would be a silent semantic change under the same contract version"
        )

        impact = result["impact"]
        assert impact["cells_changed"] > 0, (
            "this is the whole point of CF.5: cells did change, and before "
            "this field existed the MCP response reported that as zero"
        )
        assert impact["rows_modified"] > 0
        assert impact["rows_removed"] == 0
        assert impact["rows_added"] == 0
        assert impact["columns_changed"] > 0
        assert impact["steps_with_diff"] > 0

    def test_impact_has_the_full_frozen_shape(self, tmp_path):
        clean_dataset = _import_clean_dataset()
        csv = _make_row_preserving_dirty_csv(tmp_path)
        result = _run(clean_dataset(
            csv, planner_mode="rule", artifact_root=str(tmp_path / "art")
        ))
        assert set(result["impact"]) == {
            "rows_added", "rows_removed", "rows_modified", "cells_changed",
            "columns_changed", "columns_changed_names",
            "columns_added", "columns_removed",
            "steps_with_diff", "aggregation", "rounds_counted", "total_rounds",
        }
        assert result["impact"]["aggregation"] == "sum_over_steps"
        assert result["impact"]["rounds_counted"] == result["impact"]["total_rounds"] == 1


# ===========================================================================
# executed_steps[].rows_affected — was a hard-coded 0
# ===========================================================================

class TestExecutedStepsImpact:

    def test_row_removing_step_reports_its_rows(self, tmp_path):
        clean_dataset = _import_clean_dataset()
        csv = _make_duplicate_rows_csv(tmp_path)
        result = _run(clean_dataset(
            csv, planner_mode="rule", artifact_root=str(tmp_path / "art")
        ))
        assert "error" not in result, result

        dedup = next(
            (s for s in result["executed_steps"] if s["operation"] == "deduplicate"), None
        )
        assert dedup is not None, "the rule planner must plan deduplicate for 3 duplicate rows"
        assert dedup["status"] == "executed"
        assert dedup["rows_affected"] == 2, (
            "5 rows in, 3 out — this field used to be hard-coded 0 no matter what"
        )
        # rows_removed is exact for a row-removing step; rows_modified and
        # cells_changed are NOT trustworthy here (generate_diff aligns on
        # index, so surviving rows shifting up read as modifications) —
        # documented on _impact_from_diff, deliberately not asserted.
        assert dedup["impact"]["rows_removed"] == 2

    def test_every_executed_step_carries_both_fields(self, tmp_path):
        clean_dataset = _import_clean_dataset()
        csv = _make_row_preserving_dirty_csv(tmp_path)
        result = _run(clean_dataset(
            csv, planner_mode="rule", artifact_root=str(tmp_path / "art")
        ))
        executed = [s for s in result["executed_steps"] if s["status"] == "executed"]
        assert executed, "expected at least one executed mutating step"
        for step in executed:
            assert isinstance(step["rows_affected"], int)
            assert set(step["impact"]) == {
                "rows_added", "rows_removed", "rows_modified", "cells_changed",
                "columns_changed", "columns_added", "columns_removed",
            }

    def test_top_level_impact_is_the_sum_of_the_steps(self, tmp_path):
        """The documented aggregation contract, pinned so 'sum_over_steps'
        cannot quietly become something else."""
        clean_dataset = _import_clean_dataset()
        csv = _make_row_preserving_dirty_csv(tmp_path)
        result = _run(clean_dataset(
            csv, planner_mode="rule", artifact_root=str(tmp_path / "art")
        ))
        executed = [s for s in result["executed_steps"] if s["status"] == "executed"]
        for key in ("rows_added", "rows_removed", "rows_modified", "cells_changed"):
            assert result["impact"][key] == sum(s["impact"][key] for s in executed), key


# ===========================================================================
# Unit level — the helpers, without running a pipeline
# ===========================================================================

class TestImpactHelpers:

    def test_missing_diff_is_all_zero(self):
        from mcp_server.mcp_app import _impact_from_diff, _rows_affected_from_diff
        assert _impact_from_diff(None) == {
            "rows_removed": 0, "rows_modified": 0, "cells_changed": 0,
            "rows_added": 0, "columns_changed": 0,
            "columns_added": [], "columns_removed": [],
        }
        assert _rows_affected_from_diff(None) == 0
        assert _rows_affected_from_diff({"changes": None}) == 0

    def test_rows_affected_uses_the_same_definition_as_the_top_level_field(self):
        from mcp_server.mcp_app import _rows_affected_from_diff
        assert _rows_affected_from_diff({"row_count": {"before": 10, "after": 7}}) == 3
        assert _rows_affected_from_diff({"row_count": {"before": 7, "after": 10}}) == 3
        assert _rows_affected_from_diff({"row_count": {"before": 7, "after": 7}}) == 0

    def test_aggregate_sums_and_dedupes_column_names(self):
        from mcp_server.mcp_app import _aggregate_impact
        diff_a = {
            "columns_added": ["b"], "columns_removed": ["B"],
            "changes": {
                "rows_added": 0, "rows_removed": 1, "rows_modified": 2,
                "cells_changed": 3,
                "columns_with_changes": [{"column": "x"}, {"column": "y"}],
            },
        }
        diff_b = {
            "columns_added": [], "columns_removed": [],
            "changes": {
                "rows_added": 4, "rows_removed": 0, "rows_modified": 1,
                "cells_changed": 1,
                "columns_with_changes": [{"column": "y"}],
            },
        }
        agg = _aggregate_impact([diff_a, diff_b], rounds_counted=1, total_rounds=2)
        assert agg["rows_removed"] == 1
        assert agg["rows_added"] == 4
        assert agg["rows_modified"] == 3
        assert agg["cells_changed"] == 4
        assert agg["columns_changed"] == 2          # x, y — y counted once
        assert agg["columns_changed_names"] == ["x", "y"]
        assert agg["columns_added"] == ["b"]
        assert agg["columns_removed"] == ["B"]
        assert agg["steps_with_diff"] == 2
        assert (agg["rounds_counted"], agg["total_rounds"]) == (1, 2)

    def test_no_diffs_is_measurable_zero_not_missing(self):
        from mcp_server.mcp_app import _aggregate_impact
        agg = _aggregate_impact([], rounds_counted=1, total_rounds=1)
        assert agg["cells_changed"] == 0
        assert agg["steps_with_diff"] == 0
        assert agg["rounds_counted"] == 1, (
            "rounds_counted=1 with all-zero totals means 'measured, nothing "
            "changed'; rounds_counted=0 would mean 'could not be measured'"
        )
