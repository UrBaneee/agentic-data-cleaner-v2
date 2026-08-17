"""test_outlier_methods.py — Tests for the upgraded handle_outliers tool."""
from __future__ import annotations

import os
import json
import pytest
import pandas as pd

from mcp_server.tools.handle_outliers import run as handle_outliers_run


@pytest.fixture()
def run_env(tmp_path):
    """Create temp CSV + run_dir, return helper."""
    run_dir = str(tmp_path / "stage2")
    os.makedirs(os.path.join(run_dir, "data_versions"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "diffs"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)

    def write_csv(df: pd.DataFrame) -> str:
        path = str(tmp_path / "input.csv")
        df.to_csv(path, index=False)
        return path

    return run_dir, write_csv


# ---------------------------------------------------------------------------
# 1. Default behavior (iqr + clip) — default method changed from quantile_clip
# ---------------------------------------------------------------------------
class TestDefaultBehaviorUnchanged:
    def test_default_clips_all_numeric(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "age": [20, 25, 30, 35, 200],
            "revenue": [100, 200, 300, 400, 50000],
        })
        result = handle_outliers_run(write_csv(df), run_dir, params={})
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["age"].max() < 200
        assert out_df["revenue"].max() < 50000

    def test_default_change_summary_has_method_and_action(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"x": list(range(20)) + [999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={})
        cs = result["change_summary"]
        assert cs["method"] == "iqr"   # default changed: quantile_clip → iqr
        assert cs["action"] == "clip"
        assert "columns_processed" in cs

    def test_output_is_valid_csv(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"a": [1, 2, 3, 4, 1000]})
        result = handle_outliers_run(write_csv(df), run_dir, params={})
        out_df = pd.read_csv(result["output_dataset_path"])
        assert isinstance(out_df, pd.DataFrame)
        assert len(out_df) > 0


# ---------------------------------------------------------------------------
# 2. IQR method correctly identifies outliers
# ---------------------------------------------------------------------------
class TestIQRMethod:
    def test_iqr_bounds_correct(self, run_env):
        run_dir, write_csv = run_env
        # Known distribution: Q1=25, Q3=75, IQR=50 → bounds = [-50, 150]
        df = pd.DataFrame({"val": [25, 50, 75, 500]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "iqr"})
        out_df = pd.read_csv(result["output_dataset_path"])
        # 500 should be clipped
        assert out_df["val"].max() < 500

    def test_iqr_change_summary_method(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "iqr"})
        assert result["change_summary"]["method"] == "iqr"

    def test_iqr_no_outliers_unchanged(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": [10, 11, 12, 13, 14, 15]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "iqr"})
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["val"].tolist() == [10, 11, 12, 13, 14, 15]


# ---------------------------------------------------------------------------
# 3. Z-score method flags values > 3 std deviations
# ---------------------------------------------------------------------------
class TestZScoreMethod:
    def test_zscore_clips_extreme_values(self, run_env):
        run_dir, write_csv = run_env
        vals = list(range(1, 21)) + [10000]  # 10000 is way > 3 std
        df = pd.DataFrame({"val": vals})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "zscore"})
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["val"].max() < 10000

    def test_zscore_change_summary_method(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "zscore"})
        assert result["change_summary"]["method"] == "zscore"

    def test_custom_z_threshold(self, run_env):
        run_dir, write_csv = run_env
        # With z_threshold=1.0, more values will be clipped
        df = pd.DataFrame({"val": [0.0, 0.5, 1.0, 10.0, 20.0]})
        result_strict = handle_outliers_run(
            write_csv(df), run_dir, params={"method": "zscore", "z_threshold": 1.0}
        )
        out_strict = pd.read_csv(result_strict["output_dataset_path"])
        # With tight threshold, extreme values should be clipped more aggressively
        assert out_strict["val"].max() < 20.0


# ---------------------------------------------------------------------------
# 4. flag action adds {col}_is_outlier boolean column without modifying values
# ---------------------------------------------------------------------------
class TestFlagAction:
    def test_flag_adds_boolean_column(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"score": [10, 20, 30, 40, 10000]})
        result = handle_outliers_run(
            write_csv(df), run_dir, params={"action": "flag"}
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        assert "score_is_outlier" in out_df.columns
        # The boolean column should flag the outlier
        assert out_df["score_is_outlier"].sum() >= 1

    def test_flag_does_not_modify_original_values(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"score": [10, 20, 30, 40, 10000]})
        result = handle_outliers_run(
            write_csv(df), run_dir, params={"action": "flag"}
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # Original values must remain unchanged
        assert out_df["score"].tolist() == [10, 20, 30, 40, 10000]

    def test_flag_change_summary_action(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"action": "flag"})
        assert result["change_summary"]["action"] == "flag"


# ---------------------------------------------------------------------------
# 5. remove action drops rows with outlier values
# ---------------------------------------------------------------------------
class TestRemoveAction:
    def test_remove_drops_outlier_rows(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"score": [10, 20, 30, 40, 10000]})
        orig_len = len(df)
        result = handle_outliers_run(
            write_csv(df), run_dir, params={"action": "remove"}
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # The outlier row (10000) should be removed
        assert len(out_df) < orig_len
        assert 10000 not in out_df["score"].tolist()

    def test_remove_change_summary_action(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"action": "remove"})
        assert result["change_summary"]["action"] == "remove"


# ---------------------------------------------------------------------------
# 6. clip action clips values to computed bounds
# ---------------------------------------------------------------------------
class TestClipAction:
    def test_clip_values_within_bounds(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1000]})
        result = handle_outliers_run(
            write_csv(df), run_dir, params={"action": "clip", "method": "iqr"}
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # 1000 should be clipped, row count unchanged
        assert len(out_df) == len(df)
        assert out_df["val"].max() < 1000

    def test_clip_preserves_row_count(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"a": [1, 2, 3, 999], "b": [10, 20, 30, 40]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"action": "clip"})
        out_df = pd.read_csv(result["output_dataset_path"])
        assert len(out_df) == len(df)


# ---------------------------------------------------------------------------
# 7. skip_columns respected with all methods
# ---------------------------------------------------------------------------
class TestSkipColumnsWithMethods:
    def test_skip_columns_iqr_method(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "a": [1, 2, 3, 4, 1000],
            "b": [10, 20, 30, 40, 5000],
        })
        result = handle_outliers_run(
            write_csv(df), run_dir,
            params={"method": "iqr", "skip_columns": ["b"]}
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        # a should be clipped, b should be untouched
        assert out_df["a"].max() < 1000
        assert out_df["b"].max() == 5000

    def test_skip_columns_zscore_method(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({
            "x": list(range(1, 11)) + [9999],
            "y": list(range(1, 11)) + [9999],
        })
        result = handle_outliers_run(
            write_csv(df), run_dir,
            params={"method": "zscore", "skip_columns": ["y"]}
        )
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["x"].max() < 9999
        assert out_df["y"].max() == 9999


# ---------------------------------------------------------------------------
# 8. change_summary contains method and action fields
# ---------------------------------------------------------------------------
class TestChangeSummaryFields:
    def test_change_summary_structure(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(
            write_csv(df), run_dir,
            params={"method": "iqr", "action": "flag"}
        )
        cs = result["change_summary"]
        assert "method" in cs
        assert "action" in cs
        assert "columns_processed" in cs
        assert cs["method"] == "iqr"
        assert cs["action"] == "flag"

    def test_columns_processed_has_bounds_and_values_affected(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "iqr"})
        cp = result["change_summary"]["columns_processed"]
        assert len(cp) == 1
        assert "column" in cp[0]
        assert "bounds" in cp[0]
        assert "values_affected" in cp[0]
        assert "lower" in cp[0]["bounds"]
        assert "upper" in cp[0]["bounds"]


# ---------------------------------------------------------------------------
# 9. diff_path must use the shared generate_diff.py format (附录 U.6 / AJ.5
# TB5 verification bug: this tool used to hand-roll its own "MVP diff" with
# no "changes" key, so mcp_app.py's _risk_tier_for_step() always read
# impact={0,0,0} regardless of what actually got clipped — silently
# invisible to the execution_plan lineage every other mutating tool exposes.
# ---------------------------------------------------------------------------
class TestDiffUsesSharedFormat:
    def test_diff_has_changes_key_like_other_tools(self, run_env):
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(write_csv(df), run_dir, params={"method": "iqr"})
        diff = json.load(open(result["diff_path"]))
        assert "changes" in diff, (
            "handle_outliers must produce the same diff shape as "
            "handle_missing/deduplicate/coerce_types (generate_diff.py's "
            "output), not its own bespoke format"
        )
        assert "cells_changed" in diff["changes"]
        assert "rows_removed" in diff["changes"]
        assert "rows_modified" in diff["changes"]

    def test_clip_actually_reports_nonzero_cells_changed(self, run_env):
        """The bug's actual symptom: a real clip produced changes on disk
        but the diff said nothing happened. This must no longer be true."""
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(
            write_csv(df), run_dir, params={"method": "iqr", "action": "clip"}
        )
        diff = json.load(open(result["diff_path"]))
        assert diff["changes"]["cells_changed"] >= 1

    def test_skip_columns_reports_zero_cells_changed(self, run_env):
        """The other half of the bug fix: a genuine no-op (everything
        skipped) must show real zeros from generate_diff.py, not a
        format that was incapable of showing anything else."""
        run_dir, write_csv = run_env
        df = pd.DataFrame({"val": list(range(20)) + [9999]})
        result = handle_outliers_run(
            write_csv(df), run_dir,
            params={"method": "iqr", "skip_columns": ["val"]},
        )
        diff = json.load(open(result["diff_path"]))
        assert diff["changes"]["cells_changed"] == 0
