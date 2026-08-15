"""test_validate_data.py — Tests for validate_data tool, covering all checks."""
from __future__ import annotations

import os
import json
import tempfile
import shutil
import pytest
import pandas as pd

from mcp_server.tools.validate_data import run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_run_dir():
    """Return a temporary directory path (caller must clean up)."""
    return tempfile.mkdtemp()


def _write_csv(df: pd.DataFrame, dir_path: str, filename: str = "data.csv") -> str:
    path = os.path.join(dir_path, filename)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# value_ranges
# ---------------------------------------------------------------------------

class TestValueRanges:

    def test_values_in_range_pass(self, tmp_dir):
        df = pd.DataFrame({"age": [20, 30, 40, 50]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"age": {"min": 0, "max": 120}}})
        assert result["validation_passed"] is True
        assert result["violations"] == []
        assert "value_ranges" in result["checks_run"]

    def test_values_below_min_fail(self, tmp_dir):
        df = pd.DataFrame({"age": [20, -5, 30]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"age": {"min": 0, "max": 120}}})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "value_out_of_range"]
        assert len(viols) == 1
        assert viols[0]["column"] == "age"
        assert viols[0]["violations_count"] == 1
        assert -5 in viols[0]["sample_values"]

    def test_values_above_max_fail(self, tmp_dir):
        df = pd.DataFrame({"score": [50, 200, 75]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"score": {"max": 100}}})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "value_out_of_range"]
        assert len(viols) == 1
        assert viols[0]["violations_count"] == 1
        assert 200 in viols[0]["sample_values"]

    def test_one_sided_min_only(self, tmp_dir):
        df = pd.DataFrame({"price": [10, 5, 100]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"price": {"min": 8}}})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "value_out_of_range"]
        assert viols[0]["violations_count"] == 1
        assert 5 in viols[0]["sample_values"]
        # max should be None
        assert viols[0]["max"] is None

    def test_one_sided_max_only(self, tmp_dir):
        df = pd.DataFrame({"temp": [-10, 0, 40]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"temp": {"max": 35}}})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "value_out_of_range"]
        assert viols[0]["violations_count"] == 1
        assert viols[0]["min"] is None

    def test_nulls_ignored_in_range_check(self, tmp_dir):
        df = pd.DataFrame({"age": [20, None, 30]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"age": {"min": 0, "max": 100}}})
        assert result["validation_passed"] is True

    def test_sample_values_are_native_types(self, tmp_dir):
        df = pd.DataFrame({"val": [999, 1000, 1001]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"val": {"max": 500}}})
        viols = [v for v in result["violations"] if v["type"] == "value_out_of_range"]
        for sv in viols[0]["sample_values"]:
            assert isinstance(sv, (int, float, str)), f"Expected native type, got {type(sv)}"

    def test_missing_column_silently_skipped(self, tmp_dir):
        df = pd.DataFrame({"x": [1, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"value_ranges": {"nonexistent": {"min": 0}}})
        assert result["validation_passed"] is True


# ---------------------------------------------------------------------------
# patterns
# ---------------------------------------------------------------------------

class TestPatterns:

    def test_matching_values_pass(self, tmp_dir):
        df = pd.DataFrame({"email": ["a@b.com", "x@y.org"]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"patterns": {"email": r".+@.+\..+"}})
        assert result["validation_passed"] is True
        assert "patterns" in result["checks_run"]

    def test_non_matching_values_fail(self, tmp_dir):
        df = pd.DataFrame({"email": ["a@b.com", "not-an-email", "x@y.org"]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"patterns": {"email": r".+@.+\..+"}})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "pattern_mismatch"]
        assert len(viols) == 1
        assert viols[0]["column"] == "email"
        assert viols[0]["violations_count"] == 1
        assert "not-an-email" in viols[0]["sample_values"]

    def test_pattern_stored_in_violation(self, tmp_dir):
        df = pd.DataFrame({"code": ["AB1", "XY2", "bad"]})
        csv = _write_csv(df, tmp_dir)
        pattern = r"[A-Z]{2}\d"
        result = run(csv, tmp_dir, {"patterns": {"code": pattern}})
        viols = [v for v in result["violations"] if v["type"] == "pattern_mismatch"]
        assert viols[0]["pattern"] == pattern

    def test_nulls_ignored_in_pattern_check(self, tmp_dir):
        df = pd.DataFrame({"code": ["AB1", None, "XY2"]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"patterns": {"code": r"[A-Z]{2}\d"}})
        assert result["validation_passed"] is True

    def test_sample_values_are_strings(self, tmp_dir):
        df = pd.DataFrame({"col": ["bad1", "bad2", "bad3", "bad4"]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"patterns": {"col": r"\d{5}"}})
        viols = [v for v in result["violations"] if v["type"] == "pattern_mismatch"]
        for sv in viols[0]["sample_values"]:
            assert isinstance(sv, str)
        # sample capped at 3
        assert len(viols[0]["sample_values"]) <= 3

    def test_missing_column_silently_skipped(self, tmp_dir):
        df = pd.DataFrame({"x": ["a", "b"]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"patterns": {"nonexistent": r"\d+"}})
        assert result["validation_passed"] is True


# ---------------------------------------------------------------------------
# unique_columns
# ---------------------------------------------------------------------------

class TestUniqueColumns:

    def test_unique_column_passes(self, tmp_dir):
        df = pd.DataFrame({"id": [1, 2, 3, 4]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"unique_columns": ["id"]})
        assert result["validation_passed"] is True
        assert "unique_columns" in result["checks_run"]

    def test_duplicate_values_fail(self, tmp_dir):
        df = pd.DataFrame({"id": [1, 2, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"unique_columns": ["id"]})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "uniqueness_violated"]
        assert len(viols) == 1
        assert viols[0]["column"] == "id"
        # duplicate_count reflects total duplicated rows (both occurrences of 2)
        assert viols[0]["duplicate_count"] == 2
        assert 2 in viols[0]["sample_duplicates"]

    def test_sample_duplicates_capped_at_3(self, tmp_dir):
        df = pd.DataFrame({"id": [1, 1, 2, 2, 3, 3, 4, 4]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"unique_columns": ["id"]})
        viols = [v for v in result["violations"] if v["type"] == "uniqueness_violated"]
        assert len(viols[0]["sample_duplicates"]) <= 3

    def test_nulls_excluded_from_uniqueness_check(self, tmp_dir):
        df = pd.DataFrame({"id": [1, None, 2, None]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"unique_columns": ["id"]})
        # nulls are dropped before check — 1 and 2 are unique
        assert result["validation_passed"] is True

    def test_missing_column_silently_skipped(self, tmp_dir):
        df = pd.DataFrame({"x": [1, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"unique_columns": ["nonexistent"]})
        assert result["validation_passed"] is True

    def test_multiple_unique_columns(self, tmp_dir):
        df = pd.DataFrame({"id": [1, 2, 3], "code": ["a", "a", "b"]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"unique_columns": ["id", "code"]})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "uniqueness_violated"]
        assert len(viols) == 1
        assert viols[0]["column"] == "code"


# ---------------------------------------------------------------------------
# min_rows
# ---------------------------------------------------------------------------

class TestMinRows:

    def test_enough_rows_pass(self, tmp_dir):
        df = pd.DataFrame({"x": range(10)})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"min_rows": 5})
        assert result["validation_passed"] is True
        assert "min_rows" in result["checks_run"]

    def test_exact_min_rows_pass(self, tmp_dir):
        df = pd.DataFrame({"x": range(5)})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"min_rows": 5})
        assert result["validation_passed"] is True

    def test_too_few_rows_fail(self, tmp_dir):
        df = pd.DataFrame({"x": range(3)})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"min_rows": 10})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "row_count_too_low"]
        assert len(viols) == 1
        assert viols[0]["actual_rows"] == 3
        assert viols[0]["min_rows"] == 10

    def test_empty_dataframe_fails(self, tmp_dir):
        df = pd.DataFrame({"x": []})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"min_rows": 1})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "row_count_too_low"]
        assert viols[0]["actual_rows"] == 0


# ---------------------------------------------------------------------------
# Mixed: all checks pass → validation_passed=True
# ---------------------------------------------------------------------------

class TestMixedAllPass:

    def test_all_new_checks_pass_together(self, tmp_dir):
        df = pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "age": [20, 25, 30, 35, 40],
            "email": ["a@b.com", "c@d.org", "e@f.net", "g@h.io", "i@j.com"],
        })
        csv = _write_csv(df, tmp_dir)
        params = {
            "value_ranges": {"age": {"min": 0, "max": 120}},
            "patterns": {"email": r".+@.+\..+"},
            "unique_columns": ["id"],
            "min_rows": 3,
        }
        result = run(csv, tmp_dir, params)
        assert result["validation_passed"] is True
        assert result["violations"] == []
        for check in ["value_ranges", "patterns", "unique_columns", "min_rows"]:
            assert check in result["checks_run"]

    def test_all_checks_including_existing_pass(self, tmp_dir):
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Carol"],
            "score": [80, 90, 70],
        })
        csv = _write_csv(df, tmp_dir)
        params = {
            "required_columns": ["id", "name", "score"],
            "no_null_columns": ["id"],
            "max_missing_ratio_avg": 0.5,
            "value_ranges": {"score": {"min": 0, "max": 100}},
            "unique_columns": ["id"],
            "min_rows": 2,
        }
        result = run(csv, tmp_dir, params)
        assert result["validation_passed"] is True


# ---------------------------------------------------------------------------
# Mixed: one failing check → validation_passed=False with correct violation type
# ---------------------------------------------------------------------------

class TestMixedOneFail:

    def test_one_failing_value_range(self, tmp_dir):
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "score": [80, 150, 70],  # 150 is out of range
        })
        csv = _write_csv(df, tmp_dir)
        params = {
            "required_columns": ["id", "score"],
            "unique_columns": ["id"],
            "min_rows": 2,
            "value_ranges": {"score": {"min": 0, "max": 100}},
        }
        result = run(csv, tmp_dir, params)
        assert result["validation_passed"] is False
        types = [v["type"] for v in result["violations"]]
        assert "value_out_of_range" in types
        # no other violation types
        assert len(result["violations"]) == 1

    def test_one_failing_pattern(self, tmp_dir):
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "email": ["a@b.com", "bad-email", "c@d.org"],
        })
        csv = _write_csv(df, tmp_dir)
        params = {
            "required_columns": ["id", "email"],
            "unique_columns": ["id"],
            "patterns": {"email": r".+@.+\..+"},
        }
        result = run(csv, tmp_dir, params)
        assert result["validation_passed"] is False
        types = [v["type"] for v in result["violations"]]
        assert "pattern_mismatch" in types

    def test_one_failing_uniqueness(self, tmp_dir):
        df = pd.DataFrame({
            "id": [1, 1, 3],
            "score": [80, 90, 70],
        })
        csv = _write_csv(df, tmp_dir)
        params = {
            "min_rows": 2,
            "value_ranges": {"score": {"min": 0, "max": 100}},
            "unique_columns": ["id"],
        }
        result = run(csv, tmp_dir, params)
        assert result["validation_passed"] is False
        types = [v["type"] for v in result["violations"]]
        assert "uniqueness_violated" in types
        assert len(result["violations"]) == 1

    def test_one_failing_min_rows(self, tmp_dir):
        df = pd.DataFrame({"id": [1, 2], "score": [80, 90]})
        csv = _write_csv(df, tmp_dir)
        params = {
            "unique_columns": ["id"],
            "value_ranges": {"score": {"min": 0, "max": 100}},
            "min_rows": 10,
        }
        result = run(csv, tmp_dir, params)
        assert result["validation_passed"] is False
        types = [v["type"] for v in result["violations"]]
        assert "row_count_too_low" in types
        assert len(result["violations"]) == 1


# ---------------------------------------------------------------------------
# Existing behavior: required_columns, no_null_columns, max_missing_ratio_avg
# ---------------------------------------------------------------------------

class TestExistingBehavior:

    def test_required_columns_present_pass(self, tmp_dir):
        df = pd.DataFrame({"a": [1], "b": [2]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"required_columns": ["a", "b"]})
        assert result["validation_passed"] is True

    def test_required_columns_missing_fail(self, tmp_dir):
        df = pd.DataFrame({"a": [1]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"required_columns": ["a", "b"]})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "missing_required_column"]
        assert len(viols) == 1
        assert viols[0]["column"] == "b"

    def test_no_null_columns_no_nulls_pass(self, tmp_dir):
        df = pd.DataFrame({"a": [1, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"no_null_columns": ["a"]})
        assert result["validation_passed"] is True

    def test_no_null_columns_with_nulls_fail(self, tmp_dir):
        df = pd.DataFrame({"a": [1, None, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"no_null_columns": ["a"]})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "nulls_not_allowed"]
        assert len(viols) == 1
        assert viols[0]["null_count"] == 1

    def test_max_missing_ratio_avg_below_threshold_pass(self, tmp_dir):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"max_missing_ratio_avg": 0.5})
        assert result["validation_passed"] is True

    def test_max_missing_ratio_avg_above_threshold_fail(self, tmp_dir):
        df = pd.DataFrame({"a": [None, None, 3], "b": [None, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {"max_missing_ratio_avg": 0.1})
        assert result["validation_passed"] is False
        viols = [v for v in result["violations"] if v["type"] == "missing_ratio_too_high"]
        assert len(viols) == 1

    def test_no_params_always_passes(self, tmp_dir):
        df = pd.DataFrame({"x": [1, 2, 3]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {})
        assert result["validation_passed"] is True
        assert result["violations"] == []

    def test_report_written_to_disk(self, tmp_dir):
        df = pd.DataFrame({"x": [1]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {})
        assert os.path.isfile(result["report_path"])
        with open(result["report_path"]) as f:
            report = json.load(f)
        assert "validation_passed" in report
        assert "checks_run" in report

    def test_checks_run_reflects_active_params(self, tmp_dir):
        df = pd.DataFrame({"a": [1, 2]})
        csv = _write_csv(df, tmp_dir)
        result = run(csv, tmp_dir, {
            "required_columns": ["a"],
            "min_rows": 1,
        })
        assert "required_columns" in result["checks_run"]
        assert "min_rows" in result["checks_run"]
        # checks not provided should not appear
        assert "patterns" not in result["checks_run"]
        assert "value_ranges" not in result["checks_run"]
