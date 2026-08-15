"""test_handle_missing_highcard.py — Tests for high-cardinality skip in handle_missing."""
from __future__ import annotations

import os
import pytest
import pandas as pd

from mcp_server.tools.handle_missing import run as handle_missing_run


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def run_dir(tmp_path):
    rd = str(tmp_path / "test_run" / "stage2")
    os.makedirs(os.path.join(rd, "data_versions"), exist_ok=True)
    os.makedirs(os.path.join(rd, "diffs"), exist_ok=True)
    return rd


def write_csv(df: pd.DataFrame, tmp_path) -> str:
    path = str(tmp_path / "input.csv")
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHighCardinalitySkip:

    def test_high_cardinality_column_not_mode_imputed(self, tmp_path, run_dir):
        """Email column (all unique values) with 1 NaN → stays NaN, not filled with mode."""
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
                None,  # 1 missing — should NOT be mode-imputed
            ],
            "Age": [25, 30, 28, 35, 22, 40, 31, 27, 33, 29],
        })
        result = handle_missing_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        # Email should still have 1 NaN
        assert out["Email"].isna().sum() == 1

    def test_low_cardinality_column_is_mode_imputed(self, tmp_path, run_dir):
        """Department column (3 unique / 10 rows) with 1 NaN → filled with mode."""
        # Include a unique ID column so post-imputation dedup doesn't collapse rows.
        df = pd.DataFrame({
            "id": range(10),
            "Department": [
                "Engineering", "Engineering", "Engineering",
                "Marketing", "Marketing",
                "Sales", "Sales",
                "Engineering", "Marketing", None,
            ],
        })
        result = handle_missing_run(write_csv(df, tmp_path), {}, run_dir)
        out = pd.read_csv(result["output_dataset_path"])
        # The missing value should be filled (mode = "Engineering" — appears 4×)
        assert out["Department"].isna().sum() == 0
        assert out.loc[out["id"] == 9, "Department"].iloc[0] == "Engineering"

    def test_custom_id_unique_threshold(self, tmp_path, run_dir):
        """Pass id_unique_threshold=0.3 → columns with unique_ratio > 0.3 are skipped."""
        df = pd.DataFrame({
            # 5 unique values in 10 rows = 50% unique ratio → skipped at threshold=0.3
            "Category": ["A", "B", "C", "D", "E", "A", "B", "C", "D", None],
        })
        result = handle_missing_run(
            write_csv(df, tmp_path),
            {"id_unique_threshold": 0.3},
            run_dir,
        )
        out = pd.read_csv(result["output_dataset_path"])
        # Category has unique_ratio ~0.5 > 0.3 → should be skipped (NaN preserved)
        assert out["Category"].isna().sum() == 1

    def test_high_cardinality_column_appears_in_skipped_columns(self, tmp_path, run_dir):
        """result['skipped_columns'] contains the high-cardinality column with reason string."""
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
                None,
            ],
        })
        result = handle_missing_run(write_csv(df, tmp_path), {}, run_dir)
        skipped_names = [s["column"] for s in result["skipped_columns"]]
        assert "Email" in skipped_names
        # Verify the reason mentions high-cardinality
        reasons = {s["column"]: s["reason"] for s in result["skipped_columns"]}
        assert "high-cardinality" in reasons["Email"]
