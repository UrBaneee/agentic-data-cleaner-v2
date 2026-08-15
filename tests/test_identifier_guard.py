"""test_identifier_guard.py — Tests for identifier-column protection and dayfirst detection."""
from __future__ import annotations

import os
import pytest
import pandas as pd

from mcp_server.tools.profiling import run as profile_run
from mcp_server.tools.coerce_types import run as coerce_run
from mcp_server.tools.normalize_dates import run as nd_run


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def run_dir(tmp_path):
    rd = str(tmp_path / "run" / "stage1")
    for sub in ("data_versions", "diffs", "reports"):
        os.makedirs(os.path.join(rd, sub), exist_ok=True)
    return rd


def _write(df: pd.DataFrame, tmp_path, name="input.csv") -> str:
    p = str(tmp_path / name)
    df.to_csv(p, index=False)
    return p


# ---------------------------------------------------------------------------
# Profiling: is_identifier detection
# ---------------------------------------------------------------------------

class TestProfilerIdentifierFlag:

    def test_zip_code_column_flagged_as_identifier(self, tmp_path, run_dir):
        """ZipCode column must be flagged is_identifier=True by column-name keyword match.

        Note: pandas parses "01234" → int 1234 at CSV read time, so leading zeros
        are gone by the time the profiler sees the data.  Name-based detection is
        the only reliable guard in this case.
        """
        df = pd.DataFrame({
            "ZipCode": [1234, 7105, 10001, 90210, 2134],
            "Age": [25, 30, 22, 45, 38],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["ZipCode"]["is_identifier"] is True
        # Age has no identifier keyword → not flagged
        assert cols["Age"]["is_identifier"] is False

    def test_phone_column_name_triggers_identifier(self, tmp_path, run_dir):
        """Column named 'phone' flagged as identifier even though values are all digits."""
        df = pd.DataFrame({
            "phone": [5551234567, 5559876543, 5550001111],
            "salary": [50000, 60000, 55000],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["phone"]["is_identifier"] is True
        assert cols["salary"]["is_identifier"] is False

    def test_phone_like_content_triggers_identifier(self, tmp_path, run_dir):
        """Object-dtype column with hyphenated phone-like values flagged as identifier."""
        # Include a non-numeric value so pandas keeps column as object dtype,
        # making the content-based (phone-separator) check reachable.
        df = pd.DataFrame({
            "contact": [
                "555-123-4567", "555-987-6543", "555-000-1111",
                "555-222-3333", "n/a",  # forces object dtype
            ],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["contact"]["is_identifier"] is True

    def test_ssn_keyword_triggers_identifier(self, tmp_path, run_dir):
        """Column named 'ssn' is flagged as identifier."""
        df = pd.DataFrame({
            "ssn": [123456789, 987654321, 111223333],
            "age": [30, 25, 40],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["ssn"]["is_identifier"] is True

    def test_leading_zeros_in_object_column_detected(self, tmp_path, run_dir):
        """Object-dtype column with leading-zero strings flagged via content check.

        We mix in a non-numeric string ("N/A") so pandas keeps the column as
        object dtype rather than parsing everything as integers.
        """
        df = pd.DataFrame({
            "PostalCode": ["01234", "07105", "10001", "02134", "N/A"],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        # Name-based check: "postal" keyword → True (even without leading zeros)
        assert cols["PostalCode"]["is_identifier"] is True

    def test_regular_numeric_column_not_flagged_as_identifier(self, tmp_path, run_dir):
        """A plain salary column must NOT be flagged as identifier."""
        df = pd.DataFrame({
            "salary": [50000, 60000, 75000, 48000, 90000],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["salary"]["is_identifier"] is False

    def test_type_inconsistency_not_raised_for_identifier_columns(self, tmp_path, run_dir):
        """type_inconsistency signal must NOT fire when only identifier-named columns look numeric."""
        df = pd.DataFrame({
            "ZipCode": [1234, 7105, 10001],
            "Name": ["Alice", "Bob", "Carol"],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        issues = result["profile"]["issues_detected"]["static"]
        assert "type_inconsistency" not in issues

    def test_type_inconsistency_raised_for_genuine_numeric_object_column(self, tmp_path, run_dir):
        """type_inconsistency SHOULD fire when a non-identifier object column holds numeric strings."""
        df = pd.DataFrame({
            # Mixing makes pandas keep it as object dtype
            "age_str": ["25", "30", "22", "45", "invalid"],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        issues = result["profile"]["issues_detected"]["static"]
        assert "type_inconsistency" in issues


# ---------------------------------------------------------------------------
# coerce_types: secondary identifier guard
# ---------------------------------------------------------------------------

class TestCoerceTypesIdentifierGuard:

    def test_zip_column_not_coerced_even_if_passed_in_params(self, tmp_path, run_dir):
        """coerce_types must NOT include ZipCode in columns_coerced due to identifier keyword.

        Note: we assert on change_summary (not re-read dtype) because pandas will
        re-parse the output CSV and strip leading zeros regardless — the important
        thing is that coerce_types itself did not modify the column.
        """
        df = pd.DataFrame({
            "ZipCode": ["01234", "07105", None],
            "Age": ["25", "30", "22"],
        })
        path = _write(df, tmp_path)
        result = coerce_run(path, {"numeric_columns": ["ZipCode", "Age"]}, run_dir)
        coerced_names = [c["column"] for c in result["change_summary"]["columns_coerced"]]
        # ZipCode must be absent — identifier guard fired and skipped it
        assert "ZipCode" not in coerced_names
        # Age must be present — not an identifier
        assert "Age" in coerced_names

    def test_phone_column_not_coerced(self, tmp_path, run_dir):
        """Column named 'phone' must be absent from change_summary (identifier name guard)."""
        df = pd.DataFrame({
            "phone": ["5551234567", "5559876543", "n/a"],
            "score": ["95", "87", "91"],
        })
        path = _write(df, tmp_path)
        result = coerce_run(path, {"numeric_columns": ["phone", "score"]}, run_dir)
        coerced_names = [c["column"] for c in result["change_summary"]["columns_coerced"]]
        assert "phone" not in coerced_names
        assert "score" in coerced_names

    def test_non_identifier_column_is_coerced(self, tmp_path, run_dir):
        """A column named 'temperature' (no identifier keyword) IS coerced normally."""
        df = pd.DataFrame({
            "temperature": ["36.6", "37.1", "36.8", "38.0", "36.5"],
        })
        path = _write(df, tmp_path)
        result = coerce_run(path, {"numeric_columns": ["temperature"]}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        assert pd.api.types.is_numeric_dtype(out["temperature"])


# ---------------------------------------------------------------------------
# dayfirst heuristic — profiling
# ---------------------------------------------------------------------------

class TestDayfirstDetection:

    def test_dayfirst_detected_when_day_exceeds_12(self, tmp_path, run_dir):
        """Profiler sets dayfirst_likely=True when first date component > 12 (unambiguously day)."""
        df = pd.DataFrame({
            "hire_date": [
                "15/03/2023", "20/06/2022", "01/01/2020",
                "28/11/2021", "14/07/2019",
            ],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["hire_date"]["looks_date"] is True
        assert cols["hire_date"]["dayfirst_likely"] is True

    def test_dayfirst_not_set_for_iso_dates(self, tmp_path, run_dir):
        """ISO dates (YYYY-MM-DD) must NOT trigger dayfirst_likely (4-digit year comes first)."""
        df = pd.DataFrame({
            "created_at": [
                "2023-03-15", "2022-06-20", "2020-01-01",
                "2021-11-28", "2019-07-14",
            ],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["created_at"]["looks_date"] is True
        assert cols["created_at"]["dayfirst_likely"] is False

    def test_dayfirst_not_set_when_all_components_ambiguous(self, tmp_path, run_dir):
        """All-ambiguous dates (first component ≤ 12) → dayfirst_likely stays False."""
        df = pd.DataFrame({
            "dt": ["01/02/2024", "03/04/2023", "05/06/2022", "07/08/2021", "09/10/2020"],
        })
        result = profile_run(_write(df, tmp_path), {}, run_dir)
        cols = {c["name"]: c for c in result["profile"]["columns"]}
        assert cols["dt"]["looks_date"] is True
        assert cols["dt"]["dayfirst_likely"] is False


# ---------------------------------------------------------------------------
# dayfirst heuristic — normalize_dates tool
# ---------------------------------------------------------------------------

class TestNormalizeDatesWithDayfirst:

    def test_dayfirst_columns_param_parses_correctly(self, tmp_path, run_dir):
        """normalize_dates with dayfirst_columns interprets DD/MM/YYYY correctly."""
        df = pd.DataFrame({
            "hire_date": ["15/03/2023", "20/06/2022", "28/11/2021"],
        })
        path = _write(df, tmp_path)
        result = nd_run(
            path,
            {"date_columns": ["hire_date"], "dayfirst_columns": ["hire_date"]},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        assert out["hire_date"].iloc[0] == "2023-03-15"   # March 15
        assert out["hire_date"].iloc[1] == "2022-06-20"   # June 20
        assert out["hire_date"].iloc[2] == "2021-11-28"   # November 28

    def test_ambiguous_date_interpreted_differently_with_dayfirst(self, tmp_path, run_dir):
        """Ambiguous date '02/01/2024' is Jan 2 (US) vs Feb 1 (European) depending on dayfirst."""
        df_us = pd.DataFrame({"dt": ["02/01/2024"]})
        df_eu = pd.DataFrame({"dt": ["02/01/2024"]})

        path_us = _write(df_us, tmp_path, "us.csv")
        path_eu = _write(df_eu, tmp_path, "eu.csv")

        # US interpretation (dayfirst=False): month=2, day=1 → Feb 1
        result_us = nd_run(
            path_us, {"date_columns": ["dt"]}, run_dir,
        )
        out_us = pd.read_csv(result_us["output_dataset_path"])

        # European interpretation (dayfirst=True): day=2, month=1 → Jan 2
        result_eu = nd_run(
            path_eu, {"date_columns": ["dt"], "dayfirst_columns": ["dt"]}, run_dir,
        )
        out_eu = pd.read_csv(result_eu["output_dataset_path"])

        assert out_us["dt"].iloc[0] == "2024-02-01"   # February 1 (US)
        assert out_eu["dt"].iloc[0] == "2024-01-02"   # January 2 (European)

    def test_change_summary_reports_dayfirst(self, tmp_path, run_dir):
        """change_summary must include dayfirst flag per column."""
        df = pd.DataFrame({
            "dt": ["15/03/2023", "20/06/2022"],
        })
        path = _write(df, tmp_path)
        result = nd_run(
            path,
            {"date_columns": ["dt"], "dayfirst_columns": ["dt"]},
            run_dir,
        )
        col_info = result["change_summary"]["columns_normalized"][0]
        assert col_info["dayfirst"] is True
        assert col_info["values_parsed"] == 2
        assert col_info["values_failed"] == 0
