"""test_profiler_improvements.py — Tests for profiler improvements (looks_numeric threshold 75%,
element-wise date parsing).
"""
from __future__ import annotations

import os
import tempfile
import pytest
import pandas as pd

from mcp_server.tools.profiling import run as profile_run


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def profile_df(df: pd.DataFrame) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = os.path.join(tmp, "input.csv")
        df.to_csv(csv_path, index=False)
        result = profile_run(csv_path, {}, tmp)
        return result["profile"]


# ---------------------------------------------------------------------------
# looks_numeric threshold (75%)
# ---------------------------------------------------------------------------

class TestLooksNumericThreshold:

    def test_looks_numeric_at_75_percent(self):
        """Column: [1, 2, 3, 'bad', 5, 6, 7, 8] = 87.5% numeric → looks_numeric=True.

        This was False at the old 90% threshold.
        """
        df = pd.DataFrame({
            "MostlyNumeric": ["1", "2", "3", "bad", "5", "6", "7", "8"]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_numeric"] is True

    def test_looks_numeric_below_75_percent(self):
        """Column: [1, 2, 'a', 'b', 'c'] = 40% numeric → looks_numeric=False."""
        df = pd.DataFrame({
            "MixedCol": ["1", "2", "a", "b", "c"]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_numeric"] is False

    def test_looks_numeric_exactly_at_threshold(self):
        """Column: 6 numeric out of 8 = 75% → looks_numeric=True (boundary case)."""
        df = pd.DataFrame({
            "BoundaryCol": ["1", "2", "3", "4", "5", "6", "bad1", "bad2"]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_numeric"] is True

    def test_looks_numeric_just_below_threshold(self):
        """Column: 5 numeric out of 8 = 62.5% → looks_numeric=False."""
        df = pd.DataFrame({
            "BelowCol": ["1", "2", "3", "4", "5", "bad1", "bad2", "bad3"]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_numeric"] is False


# ---------------------------------------------------------------------------
# looks_date element-wise parsing
# ---------------------------------------------------------------------------

class TestLooksDateElementWise:

    def test_looks_date_detects_mixed_formats(self):
        """Column with ISO + DD/MM/YYYY + long-form dates → looks_date=True.

        This was broken before element-wise parsing fix (pandas vectorised
        pd.to_datetime fails silently on mixed-format series).
        """
        df = pd.DataFrame({
            "EventDate": [
                "2024-01-15",        # ISO format
                "20/03/2024",        # DD/MM/YYYY
                "March 5, 2024",     # long-form
                "2024-02-28",        # ISO format
                "15/04/2024",        # DD/MM/YYYY
                "January 1, 2024",   # long-form
                "2024-06-30",        # ISO format
                "01/07/2024",        # DD/MM/YYYY
                "December 31, 2024", # long-form
                "2024-11-11",        # ISO format
            ]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_date"] is True

    def test_looks_date_false_for_non_dates(self):
        """Column with random strings → looks_date=False."""
        df = pd.DataFrame({
            "RandomText": [
                "hello", "world", "foo", "bar", "baz",
                "qux", "alpha", "beta", "gamma", "delta",
            ]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_date"] is False

    def test_looks_date_iso_only(self):
        """Column with only ISO date strings → looks_date=True."""
        df = pd.DataFrame({
            "ISODate": [
                "2024-01-01", "2024-02-14", "2024-03-20",
                "2024-04-01", "2024-05-15", "2024-06-30",
            ]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_date"] is True

    def test_date_format_inconsistency_in_issues(self):
        """Mixed-format date column → 'date_format_inconsistency' in issues_detected['static']."""
        df = pd.DataFrame({
            "MixedDates": [
                "2024-01-15",
                "20/03/2024",
                "March 5, 2024",
                "2024-02-28",
                "15/04/2024",
                "January 1, 2024",
                "2024-06-30",
                "01/07/2024",
                "December 31, 2024",
                "2024-11-11",
            ]
        })
        prof = profile_df(df)
        assert "date_format_inconsistency" in prof["issues_detected"]["static"]

    def test_looks_date_false_for_numbers(self):
        """Numeric column should not be identified as date."""
        df = pd.DataFrame({
            "Score": [1.5, 2.7, 3.1, 4.8, 5.0]
        })
        prof = profile_df(df)
        col_info = prof["columns"][0]
        assert col_info["looks_date"] is False
