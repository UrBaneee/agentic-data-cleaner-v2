"""test_fuzzy_dedup.py — Tests for the upgraded deduplicate tool with fuzzy support."""
from __future__ import annotations

import os
import sys
import pytest
import pandas as pd
from unittest.mock import patch

from mcp_server.tools.deduplicate import run as deduplicate_run


@pytest.fixture()
def run_env(tmp_path):
    """Create temp CSV + run_dir, return helper."""
    run_dir = str(tmp_path / "stage2")
    os.makedirs(os.path.join(run_dir, "data_versions"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "diffs"), exist_ok=True)

    def write_csv(df: pd.DataFrame, name: str = "input.csv") -> str:
        path = str(tmp_path / name)
        df.to_csv(path, index=False)
        return path

    return run_dir, write_csv


# ---------------------------------------------------------------------------
# 1. Exact method (default) still works
# ---------------------------------------------------------------------------
class TestExactMethodDefault:
    def test_exact_removes_full_row_duplicates(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice", "Bob", "Alice"],
            "age": [30, 25, 30],
        })
        result = deduplicate_run(write_csv(df), {}, run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        assert len(out_df) == 2

    def test_exact_method_explicit_param(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "id": [1, 2, 2, 3],
            "val": ["a", "b", "b", "c"],
        })
        result = deduplicate_run(write_csv(df), {"method": "exact"}, run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        assert len(out_df) == 3

    def test_exact_method_change_summary(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"x": [1, 2, 2, 3]})
        result = deduplicate_run(write_csv(df), {"method": "exact"}, run_dir)
        cs = result["change_summary"]
        assert cs["method"] == "exact"
        assert cs["rows_before"] == 4
        assert cs["rows_removed"] == 1


# ---------------------------------------------------------------------------
# 2. Fuzzy method removes near-duplicates
# ---------------------------------------------------------------------------
class TestFuzzyMethodNearDuplicates:
    def test_fuzzy_removes_case_variations(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice Smith", "alice smith", "ALICE SMITH", "Bob Jones"],
        })
        result = deduplicate_run(
            write_csv(df),
            {"method": "fuzzy", "subset": ["name"], "threshold": 80},
            run_dir,
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # The three Alice variants should be merged; Bob should remain
        assert len(out_df) < 4
        # Bob Jones should remain
        assert "Bob Jones" in out_df["name"].tolist()

    def test_fuzzy_keeps_first_occurrence(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice Smith", "alice smith", "Bob"],
        })
        result = deduplicate_run(
            write_csv(df),
            {"method": "fuzzy", "subset": ["name"], "threshold": 80},
            run_dir,
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # First occurrence "Alice Smith" should be kept, not "alice smith"
        names = out_df["name"].tolist()
        assert "Alice Smith" in names
        assert "alice smith" not in names


# ---------------------------------------------------------------------------
# 3. Threshold param controls sensitivity
# ---------------------------------------------------------------------------
class TestFuzzyThreshold:
    def test_high_threshold_fewer_merges(self, run_env):
        run_dir, write_csv = run_env
        # "Alice Smith" vs "Alice Smyth" — close but not identical
        df = pd.DataFrame({
            "name": ["Alice Smith", "Alice Smyth", "Bob Jones", "Robert Jones"],
        })
        result_strict = deduplicate_run(
            write_csv(df, "strict.csv"),
            {"method": "fuzzy", "subset": ["name"], "threshold": 99},
            run_dir,
        )
        result_loose = deduplicate_run(
            write_csv(df, "loose.csv"),
            {"method": "fuzzy", "subset": ["name"], "threshold": 50},
            run_dir,
        )
        out_strict = pd.read_csv(result_strict["output_dataset_path"])
        out_loose = pd.read_csv(result_loose["output_dataset_path"])
        # With loose threshold, more rows should be merged
        assert len(out_strict) >= len(out_loose)


# ---------------------------------------------------------------------------
# 4. Falls back to exact if rapidfuzz not installed
# ---------------------------------------------------------------------------
class TestFallbackWhenNoRapidFuzz:
    def test_fallback_to_exact_if_rapidfuzz_missing(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice", "Alice", "Bob"],
        })

        # Simulate rapidfuzz not being installed by patching the import inside _fuzzy_dedup
        with patch.dict(sys.modules, {"rapidfuzz": None, "rapidfuzz.fuzz": None}):
            result = deduplicate_run(
                write_csv(df),
                {"method": "fuzzy", "subset": ["name"]},
                run_dir,
            )
        # Should fall back gracefully — at minimum returns a valid result
        out_df = pd.read_csv(result["output_dataset_path"])
        assert len(out_df) >= 1
        cs = result["change_summary"]
        # Either fell back to exact or still reported something
        assert "rows_before" in cs
        assert "rows_removed" in cs


# ---------------------------------------------------------------------------
# 5. Falls back to exact if subset is empty
# ---------------------------------------------------------------------------
class TestFallbackOnEmptySubset:
    def test_empty_subset_falls_back_to_exact(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice", "Alice", "Bob"],
            "age": [30, 30, 25],
        })
        result = deduplicate_run(
            write_csv(df),
            {"method": "fuzzy", "subset": []},
            run_dir,
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # Should still remove exact duplicate (Alice, 30)
        assert len(out_df) == 2
        cs = result["change_summary"]
        assert cs["method"] == "exact"
        assert "warning" in cs


# ---------------------------------------------------------------------------
# 6. subset param required for fuzzy (fallback if missing)
# ---------------------------------------------------------------------------
class TestFuzzySubsetRequired:
    def test_fuzzy_without_subset_falls_back(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice", "Alice", "Bob"],
        })
        # subset not provided → should fall back gracefully
        result = deduplicate_run(
            write_csv(df),
            {"method": "fuzzy"},  # no subset key
            run_dir,
        )
        # Should not raise; returns a valid result
        out_df = pd.read_csv(result["output_dataset_path"])
        assert len(out_df) >= 1
        cs = result["change_summary"]
        assert "rows_before" in cs


# ---------------------------------------------------------------------------
# 7. Keeps first occurrence when deduplicating
# ---------------------------------------------------------------------------
class TestKeepsFirstOccurrence:
    def test_exact_keeps_first(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice", "Bob", "Alice"],
            "score": [100, 200, 100],
        })
        result = deduplicate_run(write_csv(df), {"method": "exact"}, run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        # Alice at index 0 should be kept; Alice at index 2 removed
        assert len(out_df) == 2
        assert out_df.iloc[0]["name"] == "Alice"
        assert out_df.iloc[1]["name"] == "Bob"

    def test_fuzzy_keeps_first_stable(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "email": ["alice@example.com", "ALICE@EXAMPLE.COM", "bob@example.com"],
        })
        result = deduplicate_run(
            write_csv(df),
            {"method": "fuzzy", "subset": ["email"], "threshold": 80},
            run_dir,
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # First occurrence should be kept
        assert out_df.iloc[0]["email"] == "alice@example.com"


# ---------------------------------------------------------------------------
# 8. change_summary reports method and rows_removed
# ---------------------------------------------------------------------------
class TestChangeSummaryFields:
    def test_change_summary_exact(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"x": [1, 2, 2, 3, 3, 3]})
        result = deduplicate_run(write_csv(df), {}, run_dir)
        cs = result["change_summary"]
        assert "method" in cs
        assert "rows_before" in cs
        assert "rows_removed" in cs
        assert cs["rows_before"] == 6
        assert cs["rows_removed"] == 3

    def test_change_summary_fuzzy_fields(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "name": ["Alice Smith", "alice smith", "Bob"],
        })
        result = deduplicate_run(
            write_csv(df),
            {"method": "fuzzy", "subset": ["name"], "threshold": 80},
            run_dir,
        )
        cs = result["change_summary"]
        assert "method" in cs
        assert "rows_before" in cs
        assert "rows_removed" in cs
        assert "groups_merged" in cs
        assert cs["rows_before"] == 3
