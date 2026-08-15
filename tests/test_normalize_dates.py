"""test_normalize_dates.py — Unit tests for the normalize_dates tool."""
from __future__ import annotations

import os
import re
import pytest
import pandas as pd

from mcp_server.tools.normalize_dates import run as normalize_dates_run


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def run_dir(tmp_path):
    """Create expected subdirectory layout and return the run_dir path."""
    rd = str(tmp_path / "test_run" / "stage1")
    os.makedirs(os.path.join(rd, "data_versions"), exist_ok=True)
    os.makedirs(os.path.join(rd, "diffs"), exist_ok=True)
    os.makedirs(os.path.join(rd, "reports"), exist_ok=True)
    return rd


def write_csv(df: pd.DataFrame, tmp_path) -> str:
    path = str(tmp_path / "input.csv")
    df.to_csv(path, index=False)
    return path


ISO_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# 1. Various date formats normalized to YYYY-MM-DD
# ---------------------------------------------------------------------------

class TestDateFormatNormalization:
    def test_mm_dd_yyyy_slash_format(self, tmp_path, run_dir):
        df = pd.DataFrame({"event_date": ["01/15/2024", "06/30/2023", "12/01/2022"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["event_date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["event_date"]) == ["2024-01-15", "2023-06-30", "2022-12-01"]

    def test_dd_mon_yy_format(self, tmp_path, run_dir):
        # e.g. "15-Jan-24" style
        df = pd.DataFrame({"event_date": ["15-Jan-2024", "30-Jun-2023", "01-Dec-2022"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["event_date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["event_date"]) == ["2024-01-15", "2023-06-30", "2022-12-01"]

    def test_yyyy_mm_dd_slash_format(self, tmp_path, run_dir):
        df = pd.DataFrame({"order_date": ["2024/01/15", "2023/06/30", "2022/12/01"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["order_date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["order_date"]) == ["2024-01-15", "2023-06-30", "2022-12-01"]

    def test_already_iso_format_unchanged(self, tmp_path, run_dir):
        df = pd.DataFrame({"created_at": ["2024-01-15", "2023-06-30", "2022-12-01"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["created_at"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["created_at"]) == ["2024-01-15", "2023-06-30", "2022-12-01"]


# ---------------------------------------------------------------------------
# 2. Custom output_format param works
# ---------------------------------------------------------------------------

class TestCustomOutputFormat:
    def test_custom_output_format_dd_mm_yyyy(self, tmp_path, run_dir):
        df = pd.DataFrame({"date": ["2024-01-15", "2023-06-30"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["date"], "output_format": "%d/%m/%Y"},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["date"]) == ["15/01/2024", "30/06/2023"]

    def test_custom_output_format_reflected_in_change_summary(self, tmp_path, run_dir):
        df = pd.DataFrame({"date": ["2024-01-15"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["date"], "output_format": "%m-%d-%Y"},
            run_dir,
        )
        assert result["change_summary"]["output_format"] == "%m-%d-%Y"


# ---------------------------------------------------------------------------
# 3. Failed date values become NaN
# ---------------------------------------------------------------------------

class TestFailedDateValues:
    def test_unparseable_value_becomes_nan(self, tmp_path, run_dir):
        df = pd.DataFrame({"dt": ["2024-01-01", "not_a_date", "2024-03-15"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["dt"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert out["dt"].iloc[0] == "2024-01-01"
        assert pd.isna(out["dt"].iloc[1])
        assert out["dt"].iloc[2] == "2024-03-15"

    def test_mixed_formats_within_column(self, tmp_path, run_dir):
        # Mix of ISO dates (parse fine) and garbage (fails) within a single column.
        # pandas with errors='coerce' parses ISO-like values and returns NaT for others.
        df = pd.DataFrame({
            "ts": ["2024-01-15", "2024-06-30", "garbage_value", "also_bad"]
        })
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["ts"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # ISO dates should have parsed
        assert out["ts"].iloc[0] == "2024-01-15"
        assert out["ts"].iloc[1] == "2024-06-30"
        # garbage values should be NaN
        assert pd.isna(out["ts"].iloc[2])
        assert pd.isna(out["ts"].iloc[3])
        # change_summary reflects the right counts
        summary = result["change_summary"]["columns_normalized"]
        assert summary[0]["values_parsed"] == 2
        assert summary[0]["values_failed"] == 2


# ---------------------------------------------------------------------------
# 4. Non-date columns untouched
# ---------------------------------------------------------------------------

class TestNonDateColumnsUntouched:
    def test_non_date_columns_are_unchanged(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "event_date": ["2024-01-15", "2024-02-20"],
            "name": ["Alice", "Bob"],
            "score": [95.0, 87.5],
        })
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["event_date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["name"]) == ["Alice", "Bob"]
        assert list(out["score"]) == pytest.approx([95.0, 87.5])


# ---------------------------------------------------------------------------
# 5. Empty date_columns = no-op
# ---------------------------------------------------------------------------

class TestNoOp:
    def test_empty_date_columns_is_noop(self, tmp_path, run_dir):
        df = pd.DataFrame({"a": ["hello", "world"], "b": [1, 2]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": []},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["a"]) == ["hello", "world"]
        assert result["change_summary"]["columns_normalized"] == []

    def test_missing_date_columns_param_is_noop(self, tmp_path, run_dir):
        df = pd.DataFrame({"a": ["2024-01-01", "2024-02-01"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {},
            run_dir,
        )
        # No normalization should have happened; output still written
        assert result["change_summary"]["columns_normalized"] == []
        assert os.path.isfile(result["output_dataset_path"])

    def test_noop_still_writes_diff(self, tmp_path, run_dir):
        df = pd.DataFrame({"a": ["hello"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": []},
            run_dir,
        )
        assert os.path.isfile(result["diff_path"])


# ---------------------------------------------------------------------------
# 6. change_summary has correct values_parsed and values_failed counts
# ---------------------------------------------------------------------------

class TestChangeSummary:
    def test_values_parsed_and_failed_counts(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "dt": ["2024-01-01", "not_a_date", "2024-03-01", "also_bad", "2024-05-10"]
        })
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["dt"]},
            run_dir,
        )
        summary = result["change_summary"]["columns_normalized"]
        assert len(summary) == 1
        entry = summary[0]
        assert entry["column"] == "dt"
        assert entry["values_parsed"] == 3
        assert entry["values_failed"] == 2
        assert entry["format_used"] == "%Y-%m-%d"

    def test_multiple_columns_in_summary(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "start_date": ["2024-01-01", "2024-02-01"],
            "end_date": ["2024-03-01", "bad_date"],
        })
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["start_date", "end_date"]},
            run_dir,
        )
        summary = result["change_summary"]["columns_normalized"]
        assert len(summary) == 2
        names = [e["column"] for e in summary]
        assert "start_date" in names
        assert "end_date" in names
        end_entry = next(e for e in summary if e["column"] == "end_date")
        assert end_entry["values_failed"] == 1


# ---------------------------------------------------------------------------
# 7. Output file is valid CSV
# ---------------------------------------------------------------------------

class TestOutputFile:
    def test_output_file_exists(self, tmp_path, run_dir):
        df = pd.DataFrame({"date": ["2024-01-01"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["date"]},
            run_dir,
        )
        assert os.path.isfile(result["output_dataset_path"])

    def test_output_is_valid_csv(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "date": ["2024-01-15", "2024-02-20"],
            "name": ["Alice", "Bob"],
        })
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out.columns) == ["date", "name"]
        assert len(out) == 2

    def test_output_filename_contains_normalize_dates(self, tmp_path, run_dir):
        df = pd.DataFrame({"date": ["2024-01-01"]})
        result = normalize_dates_run(
            write_csv(df, tmp_path),
            {"date_columns": ["date"]},
            run_dir,
        )
        assert "normalize_dates" in result["output_dataset_path"]


# ---------------------------------------------------------------------------
# 8. Profiler looks_date detection triggers on date-like columns
# ---------------------------------------------------------------------------

class TestProfilerLooksDate:
    def test_profiler_detects_looks_date_on_date_column(self, tmp_path):
        from mcp_server.tools.profiling import run as profiling_run

        df = pd.DataFrame({
            "order_date": [f"2024-01-{i:02d}" for i in range(1, 11)],
            "amount": list(range(1, 11)),
        })
        path = str(tmp_path / "data.csv")
        df.to_csv(path, index=False)

        rd = str(tmp_path / "profiling_run")
        os.makedirs(os.path.join(rd, "reports"), exist_ok=True)

        result = profiling_run(path, {}, rd)
        col_map = {c["name"]: c for c in result["profile"]["columns"]}
        assert col_map["order_date"]["looks_date"] is True


# ---------------------------------------------------------------------------
# 9. Planner includes normalize_dates step when date_format_inconsistency detected
# ---------------------------------------------------------------------------

class TestPlannerIntegration:
    def test_planner_adds_normalize_dates_step(self, tmp_path):
        from agent.planner import CleaningPlanner
        from agent.skill_registry import SkillRegistry
        from agent.intent import CleaningIntent

        planner = CleaningPlanner(SkillRegistry.load_default())

        profiling_report = {
            "row_count": 100,
            "issues_detected": ["date_format_inconsistency"],
            "columns": [
                {
                    "name": "event_date",
                    "inferred_type": "object",
                    "null_ratio": 0.0,
                    "unique_ratio": 0.9,
                    "looks_date": True,
                    "looks_numeric": False,
                }
            ],
        }

        dataset_path = str(tmp_path / "data.csv")
        pd.DataFrame({"event_date": ["2024-01-01"]}).to_csv(dataset_path, index=False)

        intent = CleaningIntent(
            dataset_path=dataset_path,
            detected_issues=["date_format_inconsistency"],
        )

        plan = planner.build_plan(
            dataset_path=dataset_path,
            profiling_report=profiling_report,
            intent=intent,
            global_constraints={},
            artifacts_base_dir=str(tmp_path / "artifacts"),
            include_profiling_step=False,
        )

        step_tools = [s["mcp_tool"] for s in plan["steps"]]
        assert "normalize_dates" in step_tools

    def test_planner_skips_normalize_dates_when_no_issue(self, tmp_path):
        from agent.planner import CleaningPlanner
        from agent.skill_registry import SkillRegistry
        from agent.intent import CleaningIntent

        planner = CleaningPlanner(SkillRegistry.load_default())

        profiling_report = {
            "row_count": 100,
            "issues_detected": [],
            "columns": [
                {
                    "name": "amount",
                    "inferred_type": "float64",
                    "null_ratio": 0.0,
                    "unique_ratio": 0.9,
                    "looks_date": False,
                    "looks_numeric": True,
                }
            ],
        }

        dataset_path = str(tmp_path / "data.csv")
        pd.DataFrame({"amount": [1.0, 2.0]}).to_csv(dataset_path, index=False)

        intent = CleaningIntent(
            dataset_path=dataset_path,
            detected_issues=[],
        )

        plan = planner.build_plan(
            dataset_path=dataset_path,
            profiling_report=profiling_report,
            intent=intent,
            global_constraints={},
            artifacts_base_dir=str(tmp_path / "artifacts"),
            include_profiling_step=False,
        )

        step_tools = [s["mcp_tool"] for s in plan["steps"]]
        assert "normalize_dates" not in step_tools

    def test_planner_passes_date_columns_param(self, tmp_path):
        from agent.planner import CleaningPlanner
        from agent.skill_registry import SkillRegistry
        from agent.intent import CleaningIntent

        planner = CleaningPlanner(SkillRegistry.load_default())

        profiling_report = {
            "row_count": 50,
            "issues_detected": ["date_format_inconsistency"],
            "columns": [
                {
                    "name": "created_at",
                    "inferred_type": "object",
                    "null_ratio": 0.0,
                    "unique_ratio": 0.8,
                    "looks_date": True,
                    "looks_numeric": False,
                },
                {
                    "name": "updated_at",
                    "inferred_type": "object",
                    "null_ratio": 0.0,
                    "unique_ratio": 0.8,
                    "looks_date": True,
                    "looks_numeric": False,
                },
            ],
        }

        dataset_path = str(tmp_path / "data.csv")
        pd.DataFrame({"created_at": ["2024-01-01"], "updated_at": ["2024-02-01"]}).to_csv(
            dataset_path, index=False
        )

        intent = CleaningIntent(
            dataset_path=dataset_path,
            detected_issues=["date_format_inconsistency"],
        )

        plan = planner.build_plan(
            dataset_path=dataset_path,
            profiling_report=profiling_report,
            intent=intent,
            global_constraints={},
            artifacts_base_dir=str(tmp_path / "artifacts"),
            include_profiling_step=False,
        )

        norm_step = next(
            (s for s in plan["steps"] if s["mcp_tool"] == "normalize_dates"), None
        )
        assert norm_step is not None
        date_cols = norm_step["params"]["date_columns"]
        assert "created_at" in date_cols
        assert "updated_at" in date_cols
