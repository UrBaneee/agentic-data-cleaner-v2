"""test_coerce_types.py — Unit tests for the coerce_types tool and profiler looks_date."""
from __future__ import annotations

import os
import pytest
import pandas as pd
import numpy as np

from mcp_server.tools.coerce_types import run as coerce_types_run


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def run_dir(tmp_path):
    """Create the expected subdirectory layout and return the run_dir path."""
    rd = str(tmp_path / "test_run" / "stage1")
    os.makedirs(os.path.join(rd, "data_versions"), exist_ok=True)
    os.makedirs(os.path.join(rd, "diffs"), exist_ok=True)
    os.makedirs(os.path.join(rd, "reports"), exist_ok=True)
    return rd


def write_csv(df: pd.DataFrame, tmp_path) -> str:
    path = str(tmp_path / "input.csv")
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# 1. looks_numeric object column gets converted to float64
# ---------------------------------------------------------------------------

class TestNumericCoercion:
    def test_object_column_coerced_to_float64(self, tmp_path, run_dir):
        df = pd.DataFrame({"price": ["1.5", "2.0", "3.99"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["price"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert pd.api.types.is_float_dtype(out["price"]) or pd.api.types.is_numeric_dtype(out["price"])
        assert list(out["price"]) == pytest.approx([1.5, 2.0, 3.99])

    def test_already_numeric_column_left_alone(self, tmp_path, run_dir):
        df = pd.DataFrame({"score": [10.0, 20.0, 30.0]})
        # Passing a float64 column in numeric_columns should not break anything
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["score"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["score"]) == pytest.approx([10.0, 20.0, 30.0])

    def test_explicit_numeric_columns_param_works(self, tmp_path, run_dir):
        df = pd.DataFrame({"qty": ["100", "200", "300"], "label": ["a", "b", "c"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["qty"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert pd.api.types.is_numeric_dtype(out["qty"])
        # label should be untouched (still string)
        assert out["label"].dtype == object


# ---------------------------------------------------------------------------
# 2. looks_date object column gets converted to ISO date string (YYYY-MM-DD)
# ---------------------------------------------------------------------------

class TestDateCoercion:
    def test_date_column_coerced_to_iso_string(self, tmp_path, run_dir):
        df = pd.DataFrame({"order_date": ["2024-01-15", "2024-02-20", "2024-03-05"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"date_columns": ["order_date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["order_date"]) == ["2024-01-15", "2024-02-20", "2024-03-05"]

    def test_explicit_date_columns_param_works(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "created_at": ["2023-06-01", "2023-07-15", "2023-08-30"],
            "name": ["Alice", "Bob", "Carol"],
        })
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"date_columns": ["created_at"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # All values should be in YYYY-MM-DD format
        import re
        iso_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        for val in out["created_at"]:
            assert iso_pattern.match(str(val)), f"Not ISO format: {val}"

    def test_mixed_date_formats_handled_gracefully(self, tmp_path, run_dir):
        df = pd.DataFrame({"dt": ["2024-01-01", "01/15/2024", "March 5, 2024", "not_a_date"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"date_columns": ["dt"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # "not_a_date" keeps its text; valid dates are rewritten
        assert out["dt"].tolist() == ["2024-01-01", "2024-01-15", "2024-03-05", "not_a_date"]


# ---------------------------------------------------------------------------
# 3. Failed coercions keep their original value (not crash)
# ---------------------------------------------------------------------------

class TestFailedCoercions:
    def test_numeric_failed_coerce_keeps_value(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["1.5", "abc", "3.0"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["val"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert out["val"].tolist() == ["1.5", "abc", "3.0"]
        assert result["change_summary"]["columns_coerced"][0]["failed_examples"] == ["abc"]

    def test_date_failed_coerce_keeps_value(self, tmp_path, run_dir):
        df = pd.DataFrame({"dt": ["2024-01-01", "not_a_date", "2024-03-01"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"date_columns": ["dt"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert out["dt"].iloc[1] == "not_a_date"
        assert out["dt"].iloc[0] == "2024-01-01"
        assert out["dt"].iloc[2] == "2024-03-01"


# ---------------------------------------------------------------------------
# 4. skip_columns param is respected
# ---------------------------------------------------------------------------

class TestSkipColumns:
    def test_skip_columns_not_coerced(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "label_col": ["abc", "def", "ghi"],  # non-numeric strings to keep as object
            "price": ["1.0", "2.0", "3.0"],
        })
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {
                "numeric_columns": ["label_col", "price"],
                "skip_columns": ["label_col"],
            },
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # label_col was skipped — values remain unchanged and are non-numeric strings
        assert out["label_col"].dtype == object
        assert list(out["label_col"]) == ["abc", "def", "ghi"]
        # price should be coerced to numeric
        assert pd.api.types.is_numeric_dtype(out["price"])
        # label_col should NOT appear in change_summary (it was skipped)
        coerced_names = [e["column"] for e in result["change_summary"]["columns_coerced"]]
        assert "label_col" not in coerced_names
        assert "price" in coerced_names


# ---------------------------------------------------------------------------
# 5. Output file exists and is valid CSV
# ---------------------------------------------------------------------------

class TestOutputFile:
    def test_output_file_exists(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["1", "2", "3"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["val"]},
            run_dir,
        )
        assert os.path.isfile(result["output_dataset_path"])

    def test_output_is_valid_csv(self, tmp_path, run_dir):
        df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["a"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out.columns) == ["a", "b"]
        assert len(out) == 2

    def test_diff_file_exists(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["1", "2"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["val"]},
            run_dir,
        )
        assert os.path.isfile(result["diff_path"])


# ---------------------------------------------------------------------------
# 6. change_summary reports correct coerced_count and failed_count
# ---------------------------------------------------------------------------

class TestChangeSummary:
    def test_coerced_count_and_failed_count(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["1.0", "bad", "3.0", "also_bad", "5.0"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"numeric_columns": ["val"]},
            run_dir,
        )
        summary = result["change_summary"]["columns_coerced"]
        assert len(summary) == 1
        entry = summary[0]
        assert entry["column"] == "val"
        assert entry["coerced_count"] == 3   # 1.0, 3.0, 5.0 parsed
        assert entry["failed_count"] == 2     # bad, also_bad failed

    def test_date_coerced_count_and_failed_count(self, tmp_path, run_dir):
        df = pd.DataFrame({"dt": ["2024-01-01", "not_a_date", "2024-03-01"]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {"date_columns": ["dt"]},
            run_dir,
        )
        summary = result["change_summary"]["columns_coerced"]
        assert len(summary) == 1
        entry = summary[0]
        assert entry["column"] == "dt"
        assert entry["coerced_count"] == 2
        assert entry["failed_count"] == 1


# ---------------------------------------------------------------------------
# 7. No-op when nothing to coerce
# ---------------------------------------------------------------------------

class TestNoOp:
    def test_noop_when_empty_params(self, tmp_path, run_dir):
        df = pd.DataFrame({"a": ["hello", "world"], "b": [1, 2]})
        result = coerce_types_run(
            write_csv(df, tmp_path),
            {},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["a"]) == ["hello", "world"]
        assert result["change_summary"]["columns_coerced"] == []


# ---------------------------------------------------------------------------
# 8. Profiler looks_date detection works on date-like columns
# ---------------------------------------------------------------------------

class TestProfilerLooksDate:
    def test_profiler_detects_looks_date(self, tmp_path):
        import os
        from mcp_server.tools.profiling import run as profiling_run

        df = pd.DataFrame({
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03",
                           "2024-01-04", "2024-01-05", "2024-01-06",
                           "2024-01-07", "2024-01-08", "2024-01-09",
                           "2024-01-10"],
            "amount": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        })
        path = str(tmp_path / "data.csv")
        df.to_csv(path, index=False)

        run_dir = str(tmp_path / "profiling_run")
        os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)

        result = profiling_run(path, {}, run_dir)
        profile = result["profile"]

        col_map = {c["name"]: c for c in profile["columns"]}
        assert col_map["order_date"]["looks_date"] is True
        assert col_map["order_date"]["looks_numeric"] is False

    def test_profiler_looks_date_triggers_issue(self, tmp_path):
        import os
        from mcp_server.tools.profiling import run as profiling_run

        df = pd.DataFrame({
            "event_date": [f"2024-01-{i:02d}" for i in range(1, 11)],
            "value": list(range(10)),
        })
        path = str(tmp_path / "data2.csv")
        df.to_csv(path, index=False)

        run_dir = str(tmp_path / "profiling_run2")
        os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)

        result = profiling_run(path, {}, run_dir)
        static_issues = result["profile"]["issues_detected"]["static"]
        assert "date_format_inconsistency" in static_issues

    def test_profiler_numeric_column_not_flagged_as_date(self, tmp_path):
        import os
        from mcp_server.tools.profiling import run as profiling_run

        df = pd.DataFrame({
            "year": ["2024", "2023", "2022", "2021", "2020",
                     "2019", "2018", "2017", "2016", "2015"],
        })
        path = str(tmp_path / "data3.csv")
        df.to_csv(path, index=False)

        run_dir = str(tmp_path / "profiling_run3")
        os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)

        result = profiling_run(path, {}, run_dir)
        col_map = {c["name"]: c for c in result["profile"]["columns"]}
        # "year" as a 4-digit numeric string should be looks_numeric; looks_date should be False
        assert col_map["year"]["looks_numeric"] is True
        assert col_map["year"]["looks_date"] is False
