"""test_clean_strings.py — Unit tests for the clean_strings tool."""
from __future__ import annotations

import csv
import os
import pytest
import numpy as np
import pandas as pd

from mcp_server.tools.clean_strings import run as clean_strings_run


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


def write_csv(df: pd.DataFrame, tmp_path, quoting: bool = False) -> str:
    """Write a DataFrame to CSV. Pass quoting=True to QUOTE_ALL (preserves whitespace-only strings)."""
    path = str(tmp_path / "input.csv")
    if quoting:
        df.to_csv(path, index=False, quoting=csv.QUOTE_ALL)
    else:
        df.to_csv(path, index=False)
    return path


def read_raw_csv(path: str) -> pd.DataFrame:
    """Read CSV without converting pseudo-nulls, to verify raw string content."""
    return pd.read_csv(path, keep_default_na=False)


# ---------------------------------------------------------------------------
# 1. Trim whitespace
# ---------------------------------------------------------------------------

class TestTrim:
    def test_strips_leading_and_trailing_spaces(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["  Alice  ", " Bob", "Carol "]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["name"]) == ["Alice", "Bob", "Carol"]

    def test_trim_count_in_summary(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["  Alice  ", "Bob", "  Carol"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        # Two cells had leading/trailing whitespace
        assert result["change_summary"]["name"]["trimmed"] == 2

    def test_trim_already_clean_values_not_counted(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "Bob", "Carol"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert result["change_summary"]["name"]["trimmed"] == 0


# ---------------------------------------------------------------------------
# 2. Collapse internal whitespace
# ---------------------------------------------------------------------------

class TestCollapseWhitespace:
    def test_collapses_multiple_spaces(self, tmp_path, run_dir):
        df = pd.DataFrame({"note": ["hello   world", "foo  bar", "ok"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert out["note"].iloc[0] == "hello world"
        assert out["note"].iloc[1] == "foo bar"
        assert out["note"].iloc[2] == "ok"

    def test_collapses_tabs(self, tmp_path, run_dir):
        df = pd.DataFrame({"note": ["a\t\tb", "c"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert out["note"].iloc[0] == "a b"

    def test_collapse_count_in_summary(self, tmp_path, run_dir):
        df = pd.DataFrame({"note": ["a  b", "c   d", "e"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert result["change_summary"]["note"]["whitespace_collapsed"] == 2


# ---------------------------------------------------------------------------
# 3. Strip non-printable characters
# ---------------------------------------------------------------------------

class TestStripNonprintable:
    def test_removes_zero_width_space(self, tmp_path, run_dir):
        zwsp = "\u200b"
        df = pd.DataFrame({"val": [f"hel{zwsp}lo", "world"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert out["val"].iloc[0] == "hello"

    def test_removes_bom(self, tmp_path, run_dir):
        bom = "\ufeff"
        df = pd.DataFrame({"val": [f"{bom}start", "ok"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert out["val"].iloc[0] == "start"

    def test_removes_ascii_control_chars(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["hello\x01world", "clean"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert out["val"].iloc[0] == "helloworld"

    def test_nonprintable_count_in_summary(self, tmp_path, run_dir):
        zwsp = "\u200b"
        df = pd.DataFrame({"val": [f"a{zwsp}b", "clean", f"x{zwsp}y"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert result["change_summary"]["val"]["nonprintable_stripped"] == 2


# ---------------------------------------------------------------------------
# 4. Normalize pseudo-null strings to NaN
# ---------------------------------------------------------------------------

class TestNormalizeEmpty:
    @pytest.mark.parametrize("pseudo_null", [
        "N/A", "n/a", "NA", "null", "Null", "NULL",
        "none", "None", "NONE", "nan", "NaN",
        "-", ".", "--", "missing", "Missing", "MISSING",
        "undefined", "#N/A", "#REF!", "#VALUE!", "",
    ])
    def test_pseudo_null_becomes_nan(self, tmp_path, run_dir, pseudo_null):
        df = pd.DataFrame({"status": [pseudo_null, "active"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert pd.isna(out["status"].iloc[0]), (
            f"Expected NaN for pseudo-null {pseudo_null!r}, got {out['status'].iloc[0]!r}"
        )

    def test_whitespace_only_becomes_nan(self, tmp_path, run_dir):
        # Use quoting=True so whitespace-only strings survive the CSV round-trip
        # on write; the tool reads with keep_default_na=False so they arrive as strings.
        df = pd.DataFrame({"val": ["   ", "\t", "real"]})
        result = clean_strings_run(write_csv(df, tmp_path, quoting=True), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert pd.isna(out["val"].iloc[0])
        assert pd.isna(out["val"].iloc[1])
        assert out["val"].iloc[2] == "real"

    def test_empty_normalized_count(self, tmp_path, run_dir):
        df = pd.DataFrame({"flag": ["N/A", "null", "active", "none"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert result["change_summary"]["flag"]["empty_normalized"] == 3

    def test_real_values_not_touched(self, tmp_path, run_dir):
        df = pd.DataFrame({"city": ["New York", "London", "Tokyo"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["city"]) == ["New York", "London", "Tokyo"]


# ---------------------------------------------------------------------------
# 5. Case normalization
# ---------------------------------------------------------------------------

class TestCaseNormalization:
    def test_lowercase(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "BOB", "Carol"]})
        result = clean_strings_run(write_csv(df, tmp_path), {"case": "lower"}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["name"]) == ["alice", "bob", "carol"]

    def test_uppercase(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "bob", "Carol"]})
        result = clean_strings_run(write_csv(df, tmp_path), {"case": "upper"}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["name"]) == ["ALICE", "BOB", "CAROL"]

    def test_titlecase(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["alice smith", "bob jones"]})
        result = clean_strings_run(write_csv(df, tmp_path), {"case": "title"}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["name"]) == ["Alice Smith", "Bob Jones"]

    def test_case_not_applied_by_default(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "BOB"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        # Values should remain as-is (no case change)
        assert "Alice" in list(out["name"])
        assert "BOB" in list(out["name"])


# ---------------------------------------------------------------------------
# 6. Only object-dtype columns are modified; numeric columns untouched
# ---------------------------------------------------------------------------

class TestNumericColumnsUntouched:
    def test_numeric_column_not_in_summary(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "score": [1.0, 2.5, 3.0],
            "label": ["  a  ", "b", "c"],
        })
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert "score" not in result["change_summary"]
        assert "label" in result["change_summary"]

    def test_numeric_values_unchanged(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "amount": [100.0, 200.0, 300.0],
            "tag": ["  x  ", "y", "z"],
        })
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["amount"]) == [100.0, 200.0, 300.0]

    def test_integer_column_untouched(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "name": ["  Alice  ", "Bob", "Carol  "],
        })
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["id"]) == [1, 2, 3]
        assert list(out["name"]) == ["Alice", "Bob", "Carol"]


# ---------------------------------------------------------------------------
# 7. Column selection via params["columns"]
# ---------------------------------------------------------------------------

class TestColumnSelection:
    def test_only_specified_columns_cleaned(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "name": ["  Alice  ", "  Bob  "],
            "city": ["  New York  ", "  London  "],
        })
        result = clean_strings_run(
            write_csv(df, tmp_path), {"columns": ["name"]}, run_dir
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["name"]) == ["Alice", "Bob"]
        # city was not in params["columns"], so it should be untouched
        assert list(out["city"]) == ["  New York  ", "  London  "]

    def test_only_specified_column_in_summary(self, tmp_path, run_dir):
        df = pd.DataFrame({
            "name": ["  Alice  "],
            "city": ["  NYC  "],
        })
        result = clean_strings_run(
            write_csv(df, tmp_path), {"columns": ["name"]}, run_dir
        )
        assert "name" in result["change_summary"]
        assert "city" not in result["change_summary"]

    def test_nonexistent_column_ignored(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["  Alice  "]})
        # "ghost" column does not exist — should not raise
        result = clean_strings_run(
            write_csv(df, tmp_path), {"columns": ["name", "ghost"]}, run_dir
        )
        assert "name" in result["change_summary"]
        assert "ghost" not in result["change_summary"]


# ---------------------------------------------------------------------------
# 8. Custom operations list
# ---------------------------------------------------------------------------

class TestCustomOperations:
    def test_trim_only(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["  N/A  ", "  hello  "]})
        result = clean_strings_run(
            write_csv(df, tmp_path),
            {"operations": ["trim"]},
            run_dir,
        )
        # Read with keep_default_na=False so "N/A" is not silently converted to NaN
        # by the default pandas CSV reader — we want to verify the raw string value.
        out = read_raw_csv(result["output_dataset_path"])
        # trim removes surrounding spaces but normalize_empty is not applied
        assert out["val"].iloc[0] == "N/A"
        assert out["val"].iloc[1] == "hello"

    def test_normalize_empty_only(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["  N/A  ", "hello"]})
        result = clean_strings_run(
            write_csv(df, tmp_path),
            {"operations": ["normalize_empty"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # "  N/A  " has surrounding spaces but trim wasn't applied;
        # normalize_empty trims internally before checking → still becomes NaN
        assert pd.isna(out["val"].iloc[0])

    def test_empty_operations_list_no_changes(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["  hello  ", "  world  "]})
        result = clean_strings_run(
            write_csv(df, tmp_path),
            {"operations": []},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # No operations → values preserved as-is
        assert list(out["val"]) == ["  hello  ", "  world  "]


# ---------------------------------------------------------------------------
# 9. Output file exists and is valid CSV
# ---------------------------------------------------------------------------

class TestOutputFile:
    def test_output_file_exists(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "Bob"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert os.path.isfile(result["output_dataset_path"])

    def test_output_is_valid_csv(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "Bob"], "score": [1.0, 2.0]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out.columns) == ["name", "score"]
        assert len(out) == 2

    def test_diff_file_exists(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert os.path.isfile(result["diff_path"])

    def test_output_filename_contains_tool_name(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert "__clean_strings" in result["output_dataset_path"]


# ---------------------------------------------------------------------------
# 10. Change summary counts
# ---------------------------------------------------------------------------

class TestChangeSummary:
    def test_summary_keys_present(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["  Alice  "]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        stats = result["change_summary"]["name"]
        assert "trimmed" in stats
        assert "whitespace_collapsed" in stats
        assert "nonprintable_stripped" in stats
        assert "empty_normalized" in stats
        assert "total_cells_changed" in stats

    def test_total_cells_changed_matches_actual_changes(self, tmp_path, run_dir):
        df = pd.DataFrame({"val": ["  Alice  ", "Bob", "  Carol  "]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        # Alice and Carol had leading/trailing spaces → 2 cells changed
        assert result["change_summary"]["val"]["total_cells_changed"] == 2

    def test_null_to_nan_counted_in_total(self, tmp_path, run_dir):
        df = pd.DataFrame({"flag": ["N/A", "active", "null"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        # N/A and null → NaN = 2 cells changed
        assert result["change_summary"]["flag"]["total_cells_changed"] == 2

    def test_no_changes_returns_zero_counts(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": ["Alice", "Bob", "Carol"]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        stats = result["change_summary"]["name"]
        assert stats["trimmed"] == 0
        assert stats["whitespace_collapsed"] == 0
        assert stats["nonprintable_stripped"] == 0
        assert stats["empty_normalized"] == 0
        assert stats["total_cells_changed"] == 0


# ---------------------------------------------------------------------------
# 11. Empty DataFrame
# ---------------------------------------------------------------------------

class TestEmptyDataFrame:
    def test_empty_dataframe_no_error(self, tmp_path, run_dir):
        df = pd.DataFrame({"name": pd.Series([], dtype="object")})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert len(out) == 0
        assert "name" in result["change_summary"]

    def test_empty_dataframe_zero_counts(self, tmp_path, run_dir):
        df = pd.DataFrame({"label": pd.Series([], dtype="object")})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        stats = result["change_summary"]["label"]
        assert stats["total_cells_changed"] == 0

    def test_no_object_columns(self, tmp_path, run_dir):
        df = pd.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
        result = clean_strings_run(write_csv(df, tmp_path), {}, run_dir)
        assert result["change_summary"] == {}
        out = pd.read_csv(result["output_dataset_path"])
        assert len(out) == 3
