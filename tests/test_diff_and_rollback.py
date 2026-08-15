"""test_diff_and_rollback.py

Tests for dataset diff computation (produced by cleaning tools) and
the rollback tool that restores a prior dataset version.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from mcp_server.tools._utils import write_csv, ingest_dataset
from mcp_server.tools import clean_strings, handle_missing, deduplicate
from mcp_server.tools.rollback import run as rollback_run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _csv(df: pd.DataFrame, path: Path) -> str:
    df.to_csv(path, index=False)
    return str(path)


def _load_diff(diff_path: str) -> dict:
    return json.loads(Path(diff_path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# ingest_dataset — format passthrough / conversion
# ---------------------------------------------------------------------------

class TestIngestDataset:
    def test_csv_passthrough(self, tmp_path):
        src = tmp_path / "data.csv"
        pd.DataFrame({"a": [1, 2]}).to_csv(src, index=False)
        result = ingest_dataset(str(src))
        assert result == str(src)

    def test_unknown_extension_passthrough(self, tmp_path):
        src = tmp_path / "data.txt"
        src.write_text("a,b\n1,2\n")
        result = ingest_dataset(str(src))
        assert result == str(src)

    def test_tsv_converts_to_csv(self, tmp_path):
        src = tmp_path / "data.tsv"
        src.write_text("a\tb\n1\t2\n3\t4\n")
        result = ingest_dataset(str(src), output_dir=str(tmp_path))
        assert result.endswith(".csv")
        df = pd.read_csv(result)
        assert list(df.columns) == ["a", "b"]
        assert len(df) == 2

    def test_json_converts_to_csv(self, tmp_path):
        src = tmp_path / "data.json"
        src.write_text('[{"x": 1, "y": 2}, {"x": 3, "y": 4}]')
        result = ingest_dataset(str(src), output_dir=str(tmp_path))
        assert result.endswith(".csv")
        df = pd.read_csv(result)
        assert set(df.columns) == {"x", "y"}
        assert len(df) == 2

    def test_jsonl_converts_to_csv(self, tmp_path):
        src = tmp_path / "data.jsonl"
        src.write_text('{"a": 1}\n{"a": 2}\n')
        result = ingest_dataset(str(src), output_dir=str(tmp_path))
        df = pd.read_csv(result)
        assert len(df) == 2

    def test_parquet_converts_to_csv(self, tmp_path):
        src = tmp_path / "data.parquet"
        pd.DataFrame({"col": [10, 20, 30]}).to_parquet(src, index=False)
        result = ingest_dataset(str(src), output_dir=str(tmp_path))
        df = pd.read_csv(result)
        assert list(df["col"]) == [10, 20, 30]


# ---------------------------------------------------------------------------
# write_csv helper
# ---------------------------------------------------------------------------

class TestWriteCsv:
    def test_roundtrip(self, tmp_path):
        df = pd.DataFrame({"name": ["Alice", "Bob"], "score": [90, 85]})
        out = tmp_path / "out.csv"
        write_csv(df, out)
        df2 = pd.read_csv(out)
        assert list(df2["name"]) == ["Alice", "Bob"]

    def test_returns_path_string(self, tmp_path):
        df = pd.DataFrame({"v": [1]})
        result = write_csv(df, tmp_path / "x.csv")
        assert isinstance(result, str)
        assert result.endswith("x.csv")


# ---------------------------------------------------------------------------
# Diff produced by clean_strings
# ---------------------------------------------------------------------------

class TestCleanStringsDiff:
    def test_diff_path_created(self, tmp_path):
        df = pd.DataFrame({"name": ["  Alice  ", "Bob"]})
        src = _csv(df, tmp_path / "in.csv")
        result = clean_strings.run(src, {"operations": ["trim"]}, str(tmp_path))
        assert "diff_path" in result
        assert Path(result["diff_path"]).exists()

    def test_diff_records_cells_changed(self, tmp_path):
        df = pd.DataFrame({"name": ["  Alice  ", "Bob"]})
        src = _csv(df, tmp_path / "in.csv")
        result = clean_strings.run(src, {"operations": ["trim"]}, str(tmp_path))
        diff = _load_diff(result["diff_path"])
        # diff stats are nested under "changes"
        changes = diff.get("changes", diff)
        assert changes.get("cells_changed", 0) >= 1

    def test_diff_column_details(self, tmp_path):
        df = pd.DataFrame({"city": ["  Paris  ", "  London  "]})
        src = _csv(df, tmp_path / "in.csv")
        result = clean_strings.run(src, {"operations": ["trim"]}, str(tmp_path))
        diff = _load_diff(result["diff_path"])
        changes = diff.get("changes", diff)
        col_names = [c["column"] for c in changes.get("columns_with_changes", [])]
        assert "city" in col_names

    def test_no_changes_zero_cells(self, tmp_path):
        df = pd.DataFrame({"name": ["Alice", "Bob"]})
        src = _csv(df, tmp_path / "in.csv")
        result = clean_strings.run(src, {"operations": ["trim"]}, str(tmp_path))
        diff = _load_diff(result["diff_path"])
        changes = diff.get("changes", diff)
        assert changes.get("cells_changed", 0) == 0

    def test_diff_has_sample_values(self, tmp_path):
        df = pd.DataFrame({"tag": ["  a  ", "  b  ", "  c  "]})
        src = _csv(df, tmp_path / "in.csv")
        result = clean_strings.run(src, {"operations": ["trim"]}, str(tmp_path))
        diff = _load_diff(result["diff_path"])
        changes = diff.get("changes", diff)
        col_changes = changes.get("columns_with_changes", [])
        assert len(col_changes) > 0
        samples = col_changes[0].get("sample", [])
        assert isinstance(samples, list)


# ---------------------------------------------------------------------------
# Diff produced by handle_missing
# ---------------------------------------------------------------------------

class TestHandleMissingDiff:
    def test_diff_created_with_imputation(self, tmp_path):
        df = pd.DataFrame({"score": [1.0, None, 3.0, None, 5.0]})
        src = _csv(df, tmp_path / "in.csv")
        result = handle_missing.run(
            src,
            {"strategy": {"numeric": "median", "categorical": "mode"}},
            str(tmp_path),
        )
        assert "diff_path" in result
        assert Path(result["diff_path"]).exists()

    def test_imputed_cells_in_diff(self, tmp_path):
        df = pd.DataFrame({"score": [10.0, None, 30.0]})
        src = _csv(df, tmp_path / "in.csv")
        result = handle_missing.run(
            src,
            {"strategy": {"numeric": "median", "categorical": "mode"}},
            str(tmp_path),
        )
        diff = _load_diff(result["diff_path"])
        changes = diff.get("changes", diff)
        assert changes.get("cells_changed", 0) >= 1


# ---------------------------------------------------------------------------
# Diff produced by deduplicate
# ---------------------------------------------------------------------------

class TestDeduplicateDiff:
    def test_rows_removed_recorded_in_diff(self, tmp_path):
        df = pd.DataFrame({
            "name": ["Alice", "Alice", "Bob"],
            "age": [30, 30, 25],
        })
        src = _csv(df, tmp_path / "in.csv")
        result = deduplicate.run(src, {"method": "exact"}, str(tmp_path))
        diff = _load_diff(result["diff_path"])
        changes = diff.get("changes", diff)
        assert changes.get("rows_removed", 0) == 1

    def test_no_duplicates_zero_rows_removed(self, tmp_path):
        df = pd.DataFrame({"name": ["Alice", "Bob", "Carol"]})
        src = _csv(df, tmp_path / "in.csv")
        result = deduplicate.run(src, {"method": "exact"}, str(tmp_path))
        diff = _load_diff(result["diff_path"])
        changes = diff.get("changes", diff)
        assert changes.get("rows_removed", 0) == 0


# ---------------------------------------------------------------------------
# Rollback tool
# ---------------------------------------------------------------------------

class TestRollback:
    def test_rollback_copies_file(self, tmp_path):
        original = tmp_path / "v1.csv"
        pd.DataFrame({"x": [1, 2, 3]}).to_csv(original, index=False)

        run_dir = str(tmp_path / "run")
        result = rollback_run(
            dataset_path=str(original),
            run_dir=run_dir,
            params={"target_dataset_path": str(original)},
        )
        out = Path(result["output_dataset_path"])
        assert out.exists()
        df_out = pd.read_csv(out)
        assert list(df_out["x"]) == [1, 2, 3]

    def test_rollback_creates_report(self, tmp_path):
        original = tmp_path / "v1.csv"
        pd.DataFrame({"x": [1]}).to_csv(original, index=False)

        result = rollback_run(
            dataset_path=str(original),
            run_dir=str(tmp_path / "run"),
            params={"target_dataset_path": str(original)},
        )
        report = json.loads(Path(result["report_path"]).read_text())
        assert report["tool"] == "rollback"
        assert "output_dataset_path" in report

    def test_rollback_to_explicit_path(self, tmp_path):
        original = tmp_path / "v1.csv"
        pd.DataFrame({"y": [7, 8]}).to_csv(original, index=False)
        dest = tmp_path / "restored.csv"

        result = rollback_run(
            dataset_path=str(original),
            run_dir=str(tmp_path / "run"),
            params={
                "target_dataset_path": str(original),
                "copy_to": str(dest),
            },
        )
        assert Path(result["output_dataset_path"]) == dest
        assert dest.exists()

    def test_rollback_missing_target_raises(self, tmp_path):
        with pytest.raises(ValueError, match="target_dataset_path"):
            rollback_run(
                dataset_path=str(tmp_path / "x.csv"),
                run_dir=str(tmp_path / "run"),
                params={},
            )

    def test_rollback_nonexistent_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            rollback_run(
                dataset_path=str(tmp_path / "x.csv"),
                run_dir=str(tmp_path / "run"),
                params={"target_dataset_path": str(tmp_path / "does_not_exist.csv")},
            )


# ---------------------------------------------------------------------------
# Diff accumulation across multiple steps (integration)
# ---------------------------------------------------------------------------

class TestMultiStepDiffs:
    """Run two tools back-to-back and verify both diffs are independent."""

    def test_two_steps_produce_two_diffs(self, tmp_path):
        df = pd.DataFrame({
            "name": ["  Alice  ", "  Alice  ", "Bob"],
            "score": [1.0, 1.0, None],
        })
        src = _csv(df, tmp_path / "raw.csv")

        # Step 1: clean strings
        r1 = clean_strings.run(src, {"operations": ["trim"]}, str(tmp_path / "step1"))
        diff1 = _load_diff(r1["diff_path"])

        # Step 2: handle missing on the cleaned output
        r2 = handle_missing.run(
            r1["output_dataset_path"],
            {"strategy": {"numeric": "median", "categorical": "mode"}},
            str(tmp_path / "step2"),
        )
        diff2 = _load_diff(r2["diff_path"])

        # Each diff is independent — step1 changes names, step2 changes scores
        c1 = diff1.get("changes", diff1)
        c2 = diff2.get("changes", diff2)
        assert c1.get("cells_changed", 0) >= 1   # whitespace trimmed
        assert c2.get("cells_changed", 0) >= 1   # NaN filled
