"""test_case_normalization.py — Tests for case normalization in profiling and clean_strings."""
from __future__ import annotations

import os
import tempfile
import pytest
import pandas as pd

from mcp_server.tools.profiling import run as profile_run
from mcp_server.tools.clean_strings import run as cs_run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def profile_df(df: pd.DataFrame) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "input.csv")
        df.to_csv(csv_path, index=False)
        result = profile_run(csv_path, {}, tmp)
        return result["profile"]


@pytest.fixture()
def run_dir(tmp_path):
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
# Profiling: case inconsistency detection
# ---------------------------------------------------------------------------

class TestProfilerCaseInconsistency:

    def test_profiler_detects_case_inconsistency(self):
        """Department-like column with Engineering/engineering/ENGINEERING → case_inconsistent=True."""
        df = pd.DataFrame({
            "Department": [
                "Engineering", "engineering", "ENGINEERING",
                "Marketing", "Marketing", "marketing",
            ]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["case_inconsistent"] is True
        assert "case_inconsistency" in prof["issues_detected"]["static"]

    def test_profiler_no_false_positive_on_high_cardinality(self):
        """Email-like column (all unique values) → case_inconsistent=False."""
        df = pd.DataFrame({
            "Email": [
                "alice@example.com",
                "bob@example.com",
                "carol@example.com",
                "dave@example.com",
                "eve@example.com",
                "frank@example.com",
                "grace@example.com",
                "henry@example.com",
                "ivan@example.com",
                "julia@example.com",
            ]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["case_inconsistent"] is False

    def test_profiler_no_false_positive_on_consistent_case(self):
        """Column with only one case variant (all 'Engineering') → case_inconsistent=False."""
        df = pd.DataFrame({
            "Department": ["Engineering", "Engineering", "Engineering", "Marketing", "Marketing"]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["case_inconsistent"] is False

    def test_profiler_case_inconsistent_field_in_column_stats(self):
        """Verify the 'case_inconsistent' key exists in prof['columns'][i]."""
        df = pd.DataFrame({
            "Status": ["Active", "active", "ACTIVE", "Inactive", "Inactive"]
        })
        prof = profile_df(df)
        for col_info in prof["columns"]:
            assert "case_inconsistent" in col_info, (
                f"'case_inconsistent' key missing in column stats for {col_info['name']}"
            )


# ---------------------------------------------------------------------------
# clean_strings: case_columns normalization
# ---------------------------------------------------------------------------

class TestCleanStringsCaseColumns:

    def test_clean_strings_case_columns_normalizes_to_most_frequent(self, tmp_path, run_dir):
        """'Engineering'(×3), 'engineering'(×1) → all become 'Engineering'."""
        df = pd.DataFrame({
            "Department": ["Engineering", "Engineering", "Engineering", "engineering"]
        })
        result = cs_run(
            write_csv(df, tmp_path),
            {"case_columns": ["Department"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["Department"]) == ["Engineering", "Engineering", "Engineering", "Engineering"]

    def test_clean_strings_case_columns_multiple_columns(self, tmp_path, run_dir):
        """Normalize Department AND Status simultaneously."""
        df = pd.DataFrame({
            "Department": ["Engineering", "engineering", "Engineering"],
            "Status": ["Active", "active", "Active"],
        })
        result = cs_run(
            write_csv(df, tmp_path),
            {"case_columns": ["Department", "Status"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert out["Department"].nunique() == 1
        assert out["Status"].nunique() == 1
        # Most frequent variant should win
        assert out["Department"].iloc[0] == "Engineering"
        assert out["Status"].iloc[0] == "Active"

    def test_clean_strings_case_columns_empty_list_is_noop(self, tmp_path, run_dir):
        """case_columns=[] → data unchanged."""
        df = pd.DataFrame({
            "Department": ["Engineering", "engineering", "Marketing"]
        })
        result = cs_run(
            write_csv(df, tmp_path),
            {"case_columns": []},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert list(out["Department"]) == ["Engineering", "engineering", "Marketing"]

    def test_clean_strings_case_columns_skips_numeric_dtype(self, tmp_path, run_dir):
        """Numeric column in case_columns → not touched (no crash)."""
        df = pd.DataFrame({
            "Score": [1.0, 2.0, 3.0],
            "Department": ["Engineering", "engineering", "Engineering"],
        })
        # Should not raise even though Score is numeric
        result = cs_run(
            write_csv(df, tmp_path),
            {"case_columns": ["Score", "Department"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # Numeric column untouched
        assert list(out["Score"]) == [1.0, 2.0, 3.0]

    def test_clean_strings_case_columns_in_change_summary(self, tmp_path, run_dir):
        """result['case_changes'] key exists and has correct counts."""
        df = pd.DataFrame({
            "Department": ["Engineering", "Engineering", "Engineering", "engineering"]
        })
        result = cs_run(
            write_csv(df, tmp_path),
            {"case_columns": ["Department"]},
            run_dir,
        )
        assert "case_changes" in result
        assert "Department" in result["case_changes"]
        dept_changes = result["case_changes"]["Department"]
        # 1 value was normalized ("engineering" → "Engineering")
        assert dept_changes["values_normalized"] == 1


# ---------------------------------------------------------------------------
# Abbreviation casing detection and normalization
# ---------------------------------------------------------------------------

class TestAbbreviationCasing:

    def test_profiler_detects_abbreviation_casing(self, tmp_path, run_dir):
        """Column with Title Case long values + short lowercase values → abbreviation_casing=True."""
        df = pd.DataFrame({
            "Department": [
                "Engineering", "Finance", "Marketing", "Sales",
                "hr", "it",  # short lowercase abbreviations
                "Engineering", "Finance", "hr",
            ]
        })
        result = profile_run(write_csv(df, tmp_path), {}, run_dir)
        col = next(c for c in result["profile"]["columns"] if c["name"] == "Department")
        assert col["abbreviation_casing"] is True
        # case_inconsistent should stay False — only one variant of "hr" exists
        assert col["case_inconsistent"] is False

    def test_profiler_no_false_positive_all_title_case(self, tmp_path, run_dir):
        """Column with only Title Case values → abbreviation_casing=False."""
        df = pd.DataFrame({
            "Department": ["Engineering", "Finance", "Marketing", "Sales", "Engineering"]
        })
        result = profile_run(write_csv(df, tmp_path), {}, run_dir)
        col = next(c for c in result["profile"]["columns"] if c["name"] == "Department")
        assert col["abbreviation_casing"] is False

    def test_profiler_no_false_positive_all_short(self, tmp_path, run_dir):
        """Column with only short lowercase values (no Title Case peers) → False."""
        df = pd.DataFrame({
            "status": ["low", "mid", "high", "low", "mid"]
        })
        result = profile_run(write_csv(df, tmp_path), {}, run_dir)
        col = next(c for c in result["profile"]["columns"] if c["name"] == "status")
        assert col["abbreviation_casing"] is False

    def test_clean_strings_abbreviation_columns_uppercases_short_values(self, tmp_path, run_dir):
        """clean_strings abbreviation_columns converts 'hr' → 'HR', 'it' → 'IT'."""
        from mcp_server.tools.clean_strings import run as clean_run
        df = pd.DataFrame({
            "Department": [
                "Engineering", "Finance", "hr", "it",
                "Marketing", "hr", "Engineering",
            ]
        })
        path = write_csv(df, tmp_path)
        result = clean_run(path, {"abbreviation_columns": ["Department"]}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert "hr" not in out["Department"].values
        assert "it" not in out["Department"].values
        assert "HR" in out["Department"].values
        assert "IT" in out["Department"].values
        assert result["abbreviation_changes"]["Department"]["values_normalized"] > 0

    def test_clean_strings_skips_non_alpha_short_values(self, tmp_path, run_dir):
        """Short values containing digits or punctuation are NOT uppercased."""
        from mcp_server.tools.clean_strings import run as clean_run
        df = pd.DataFrame({
            "code": ["Engineering", "Finance", "a1", "b2", "Marketing"]
        })
        path = write_csv(df, tmp_path)
        result = clean_run(path, {"abbreviation_columns": ["code"]}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        # "a1" has digits — must stay unchanged
        assert "a1" in out["code"].values

    def test_clean_strings_abbreviation_does_not_affect_regular_columns(self, tmp_path, run_dir):
        """Columns NOT in abbreviation_columns are not affected."""
        from mcp_server.tools.clean_strings import run as clean_run
        df = pd.DataFrame({
            "Dept": ["Engineering", "hr", "Finance"],
            "Status": ["active", "inactive", "active"],
        })
        path = write_csv(df, tmp_path)
        result = clean_run(path, {"abbreviation_columns": ["Dept"]}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        # Status not in abbreviation_columns — stays lowercase
        assert list(out["Status"]) == ["active", "inactive", "active"]
        # Dept — hr is fixed
        assert "HR" in out["Dept"].values
