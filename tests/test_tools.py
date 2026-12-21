"""test_tools.py — Unit tests for tool-level logic (normalize_schema, handle_missing, handle_outliers)."""
from __future__ import annotations

import os
import json
import tempfile
import shutil
import pytest
import pandas as pd

# ---------------------------------------------------------------------------
# normalize_schema: _to_snake tests
# ---------------------------------------------------------------------------
from mcp_server.tools.normalize_schema import _to_snake


class TestToSnake:
    """Exhaustive tests for the _to_snake column-name normalizer."""

    # --- Basic cases ---
    def test_already_snake(self):
        assert _to_snake("user_id") == "user_id"

    def test_uppercase(self):
        assert _to_snake("TRANSACTION_DATETIME") == "transaction_datetime"

    def test_strip_whitespace(self):
        assert _to_snake("  Order_Amount  ") == "order_amount"

    # --- Special character removal ---
    def test_hash_removed(self):
        assert _to_snake("User_ID_789#") == "user_id_789"

    def test_question_marks_removed(self):
        assert _to_snake("Logistics_Status???") == "logistics_status"

    def test_emoji_removed(self):
        assert _to_snake("📞Contact_Phone") == "contact_phone"

    def test_parentheses_removed(self):
        assert _to_snake("Order_Amount_(USD)") == "order_amount_usd"

    def test_special_chars_removed(self):
        assert _to_snake("Meaningless_Column_&*()") == "meaningless_column"

    # --- Slash / @ as word separators ---
    def test_slash_separator(self):
        assert _to_snake("Transaction_Success_Y/N") == "transaction_success_y_n"

    def test_at_separator(self):
        result = _to_snake("Product_SKU@2026")
        assert result == "product_sku_2026"

    def test_pipe_separator(self):
        assert _to_snake("A|B|C") == "a_b_c"

    def test_backslash_separator(self):
        assert _to_snake("path\\to\\file") == "path_to_file"

    # --- camelCase splitting ---
    def test_camel_case_split(self):
        assert _to_snake("camelCaseColumn") == "camel_case_column"

    def test_camel_case_brand(self):
        # WeChat splits at We_Chat — expected for snake_case
        result = _to_snake("WeChat_Mini_Program")
        assert "we_chat" in result
        assert "mini_program" in result

    def test_complex_camel_with_slash(self):
        result = _to_snake("Order_Source-APP/WEB/WeChat_Mini_Program")
        assert "app" in result
        assert "web" in result
        assert "mini_program" in result
        # Slashes should create separate tokens
        assert "appweb" not in result

    # --- Uppercase run splitting ---
    def test_uppercase_run(self):
        # HTMLParser → html_parser
        result = _to_snake("HTMLParser")
        assert result == "html_parser"

    def test_uppercase_run_mid_word(self):
        result = _to_snake("parseXMLDocument")
        assert result == "parse_xml_document"

    # --- Letter-digit boundary ---
    def test_letter_digit_boundary(self):
        assert _to_snake("SKU2026") == "sku_2026"

    def test_digit_letter_boundary(self):
        assert _to_snake("v2Release") == "v_2_release"

    # --- Trailing / leading underscores ---
    def test_trailing_underscore_stripped(self):
        assert _to_snake("Remarks___") == "remarks"

    def test_leading_underscore_stripped(self):
        assert _to_snake("___private") == "private"

    # --- Repeated underscores ---
    def test_collapsed_underscores(self):
        assert _to_snake("a___b___c") == "a_b_c"

    # --- Edge cases ---
    def test_empty_string(self):
        assert _to_snake("") == ""

    def test_only_special_chars(self):
        assert _to_snake("!@#$%") == ""

    def test_single_word(self):
        assert _to_snake("name") == "name"

    def test_hyphenated(self):
        assert _to_snake("first-name") == "first_name"


# ---------------------------------------------------------------------------
# handle_missing: dedup-after-imputation tests
# ---------------------------------------------------------------------------
from mcp_server.tools.handle_missing import run as handle_missing_run
from mcp_server.tools.deduplicate import run as deduplicate_run


class TestHandleMissingDedup:
    """Tests that handle_missing removes duplicates created by imputation."""

    @pytest.fixture(autouse=True)
    def _setup_teardown(self, tmp_path):
        """Create a temporary run directory structure."""
        self.run_dir = str(tmp_path / "test_run" / "stage2")
        os.makedirs(os.path.join(self.run_dir, "data_versions"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "diffs"), exist_ok=True)
        self.tmp_path = tmp_path
        yield

    def _write_csv(self, df: pd.DataFrame) -> str:
        path = str(self.tmp_path / "input.csv")
        df.to_csv(path, index=False)
        return path

    def test_no_duplicates_without_nulls(self):
        """All rows unique, no nulls → no rows removed."""
        df = pd.DataFrame({
            "name": ["Alice", "Bob", "Carol"],
            "age": [25, 30, 35],
        })
        result = handle_missing_run(self._write_csv(df), {}, self.run_dir)
        assert "duplicates_removed" not in result
        assert result["rows_before"] == 3
        assert result["rows_after"] == 3

    def test_keeps_duplicates_created_by_mode_fill(self):
        """Two rows differ only in a null categorical → become duplicates after mode fill and are kept."""
        df = pd.DataFrame({
            "id": [1, 2, 3, 3],
            "status": ["active", "active", "active", None],
            "score": [100.0, 90.0, 80.0, 80.0],
        })
        # Row 3 (id=3, active, 80) and row 4 (id=3, None→active, 80) become identical
        result = handle_missing_run(self._write_csv(df), {}, self.run_dir)
        assert result["rows_after"] == 4

    def test_keeps_duplicates_created_by_median_fill(self):
        """Two rows differ only in a null numeric → become duplicates after median fill; only deduplicate removes them."""
        df = pd.DataFrame({
            "name": ["Alice", "Alice"],
            "score": [50.0, None],  # median = 50.0
        })
        result = handle_missing_run(self._write_csv(df), {}, self.run_dir)
        assert result["rows_after"] == 2
        deduped = deduplicate_run(result["output_dataset_path"], {}, self.run_dir)
        assert len(pd.read_csv(deduped["output_dataset_path"])) == 1

    def test_preserves_non_duplicate_rows(self):
        """After fill, rows are still unique → no rows removed."""
        df = pd.DataFrame({
            "name": ["Alice", "Bob", "Carol"],
            "age": [25, None, 35],  # Bob gets median 30
        })
        result = handle_missing_run(self._write_csv(df), {}, self.run_dir)
        assert result["rows_after"] == 3

    def test_output_file_exists(self):
        """Output CSV is written and readable."""
        df = pd.DataFrame({
            "x": [1, 2, None],
            "y": ["a", "b", "a"],
        })
        result = handle_missing_run(self._write_csv(df), {}, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        assert len(out_df) == result["rows_after"]
        assert out_df["x"].isna().sum() == 0


# ---------------------------------------------------------------------------
# handle_missing: params (skip_columns, null_threshold, strategy) tests
# ---------------------------------------------------------------------------


class TestHandleMissingParams:
    """Tests for handle_missing params: skip_columns, null_threshold, strategy."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.run_dir = str(tmp_path / "test_run" / "stage2")
        os.makedirs(os.path.join(self.run_dir, "data_versions"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "diffs"), exist_ok=True)
        self.tmp_path = tmp_path
        yield

    def _write_csv(self, df: pd.DataFrame) -> str:
        path = str(self.tmp_path / "input.csv")
        df.to_csv(path, index=False)
        return path

    def test_backward_compat_empty_params(self):
        """Empty params → fills everything (same as before)."""
        df = pd.DataFrame({
            "age": [25, None, 35],
            "status": ["active", None, "active"],
        })
        result = handle_missing_run(self._write_csv(df), {}, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["age"].isna().sum() == 0
        assert out_df["status"].isna().sum() == 0
        assert result["skipped_columns"] == []

    def test_skip_columns_preserves_nulls(self):
        """Columns in skip_columns retain their NaN values."""
        df = pd.DataFrame({
            "age": [25, None, 35],
            "sleeve_length": [None, "long", None],
            "score": [10, 20, None],
        })
        params = {"skip_columns": ["sleeve_length", "score"]}
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        # age should be filled
        assert out_df["age"].isna().sum() == 0
        # sleeve_length and score should still have nulls
        assert out_df["sleeve_length"].isna().sum() == 2
        assert out_df["score"].isna().sum() == 1
        # skipped_columns reported
        skipped_names = [s["column"] for s in result["skipped_columns"]]
        assert "sleeve_length" in skipped_names
        assert "score" in skipped_names

    def test_null_threshold_auto_skips(self):
        """Columns with null_ratio > null_threshold are auto-skipped."""
        df = pd.DataFrame({
            "age": [25, 30, 35, 40, 50],
            "rare_field": [None, None, None, None, "value"],  # 80% null
        })
        params = {"null_threshold": 0.5}
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        # rare_field should still have nulls (80% > 50% threshold)
        assert out_df["rare_field"].isna().sum() == 4
        skipped_names = [s["column"] for s in result["skipped_columns"]]
        assert "rare_field" in skipped_names

    def test_skipped_columns_reported_in_result(self):
        """Result includes skipped_columns with reasons."""
        df = pd.DataFrame({
            "a": [1, None, 3],
            "b": [None, None, None],  # 100% null
        })
        params = {"skip_columns": ["a"], "null_threshold": 0.9}
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        assert len(result["skipped_columns"]) == 2
        reasons = {s["column"]: s["reason"] for s in result["skipped_columns"]}
        assert reasons["a"] == "skip_columns"
        assert "null_ratio" in reasons["b"]

    def test_strategy_mean(self):
        """strategy.numeric = 'mean' uses mean instead of median."""
        df = pd.DataFrame({
            "id": [1, 2, 3, 4],  # unique ID prevents post-imputation dedup
            "val": [10.0, 20.0, 30.0, None],  # mean=20, median=20
        })
        params = {"strategy": {"numeric": "mean"}}
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["val"].isna().sum() == 0
        assert out_df["val"].iloc[3] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# handle_outliers: skip_columns tests
# ---------------------------------------------------------------------------
from mcp_server.tools.handle_outliers import run as handle_outliers_run


class TestHandleOutliersSkipColumns:
    """Tests for handle_outliers skip_columns support."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.run_dir = str(tmp_path / "test_run" / "stage2")
        os.makedirs(os.path.join(self.run_dir, "data_versions"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "diffs"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "reports"), exist_ok=True)
        self.tmp_path = tmp_path
        yield

    def _write_csv(self, df: pd.DataFrame) -> str:
        path = str(self.tmp_path / "input.csv")
        df.to_csv(path, index=False)
        return path

    def test_backward_compat_clips_all_numeric(self):
        """No skip_columns → all numeric columns are clipped (backward compat)."""
        df = pd.DataFrame({
            "age": [20, 25, 30, 35, 200],       # 200 is outlier
            "revenue": [100, 200, 300, 400, 50000],  # 50000 is outlier
        })
        result = handle_outliers_run(self._write_csv(df), self.run_dir, params={})
        out_df = pd.read_csv(result["output_dataset_path"])
        # Both columns should be clipped
        assert out_df["age"].max() < 200
        assert out_df["revenue"].max() < 50000

    def test_skip_columns_preserves_values(self):
        """Columns in skip_columns are NOT clipped — extreme values preserved."""
        df = pd.DataFrame({
            "age": [20, 25, 30, 35, 200],
            "revenue": [100, 200, 300, 400, 50000],
        })
        params = {"skip_columns": ["revenue"]}
        result = handle_outliers_run(self._write_csv(df), self.run_dir, params=params)
        out_df = pd.read_csv(result["output_dataset_path"])
        # age should be clipped
        assert out_df["age"].max() < 200
        # revenue should be UNTOUCHED
        assert out_df["revenue"].max() == 50000
        # skipped_columns reported
        skipped_names = [s["column"] for s in result["skipped_columns"]]
        assert "revenue" in skipped_names

    def test_columns_plus_skip_interaction(self):
        """When both 'columns' and 'skip_columns' are set, skip takes priority."""
        df = pd.DataFrame({
            "a": [1, 2, 3, 4, 1000],
            "b": [10, 20, 30, 40, 5000],
            "c": [100, 200, 300, 400, 99999],
        })
        params = {
            "columns": ["a", "b", "c"],
            "skip_columns": ["b", "c"],
        }
        result = handle_outliers_run(self._write_csv(df), self.run_dir, params=params)
        out_df = pd.read_csv(result["output_dataset_path"])
        # a should be clipped
        assert out_df["a"].max() < 1000
        # b and c should be untouched
        assert out_df["b"].max() == 5000
        assert out_df["c"].max() == 99999


# ---------------------------------------------------------------------------
# handle_missing: KNN imputation tests
# ---------------------------------------------------------------------------
from unittest.mock import patch


class TestHandleMissingKNN:
    """Tests for handle_missing with strategy.numeric = 'knn'."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.run_dir = str(tmp_path / "test_run" / "stage2")
        os.makedirs(os.path.join(self.run_dir, "data_versions"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "diffs"), exist_ok=True)
        self.tmp_path = tmp_path
        yield

    def _write_csv(self, df: pd.DataFrame) -> str:
        path = str(self.tmp_path / "input.csv")
        df.to_csv(path, index=False)
        return path

    def test_knn_fills_numeric_nulls(self):
        """KNN imputation fills missing values in numeric columns."""
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, None, 5.0],
            "b": [10.0, 20.0, None, 40.0, 50.0],
        })
        params = {"strategy": {"numeric": "knn"}}
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["a"].isna().sum() == 0
        assert out_df["b"].isna().sum() == 0

    def test_knn_no_nulls_in_numeric_columns(self):
        """After KNN imputation, no numeric nulls remain (when null_threshold allows)."""
        df = pd.DataFrame({
            "x": [1.0, None, 3.0, None, 5.0],
            "y": [None, 2.0, 3.0, 4.0, None],
            "z": [10.0, 20.0, 30.0, 40.0, 50.0],
        })
        params = {"strategy": {"numeric": "knn"}}
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        for col in ["x", "y", "z"]:
            assert out_df[col].isna().sum() == 0, f"Column {col} still has nulls"

    def test_knn_fallback_when_sklearn_unavailable(self):
        """Falls back to median and adds knn_fallback key when sklearn is not available."""
        import mcp_server.tools.handle_missing as hm_module

        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, None, 5.0],
            "b": [10.0, 20.0, None, 40.0, 50.0],
        })
        params = {"strategy": {"numeric": "knn"}}

        with patch.object(hm_module, "KNNImputer", None):
            result = handle_missing_run(self._write_csv(df), params, self.run_dir)

        assert "knn_fallback" in result
        assert "sklearn" in result["knn_fallback"].lower()
        # Nulls should still be filled via median fallback
        out_df = pd.read_csv(result["output_dataset_path"])
        assert out_df["a"].isna().sum() == 0
        assert out_df["b"].isna().sum() == 0

    def test_knn_does_not_affect_categorical_columns(self):
        """Categorical columns are filled with their own strategy, not KNN."""
        df = pd.DataFrame({
            "score": [1.0, 2.0, None, 4.0],
            "label": ["cat", None, "cat", "dog"],
        })
        params = {
            "strategy": {"numeric": "knn", "categorical": "mode"},
        }
        result = handle_missing_run(self._write_csv(df), params, self.run_dir)
        out_df = pd.read_csv(result["output_dataset_path"])
        # numeric column filled
        assert out_df["score"].isna().sum() == 0
        # categorical column filled with mode ("cat")
        assert out_df["label"].isna().sum() == 0
        assert out_df["label"].iloc[1] == "cat"

    def test_knn_custom_n_neighbors(self):
        """Custom knn_neighbors param is passed through to KNNImputer."""
        import mcp_server.tools.handle_missing as hm_module

        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, None, 5.0],
            "b": [10.0, 20.0, None, 40.0, 50.0],
        })
        params = {"strategy": {"numeric": "knn"}, "knn_neighbors": 3}

        captured = {}

        original_knn = hm_module.KNNImputer

        class CapturingKNNImputer:
            def __init__(self, n_neighbors=5):
                captured["n_neighbors"] = n_neighbors
                self._inner = original_knn(n_neighbors=n_neighbors)

            def fit_transform(self, X):
                return self._inner.fit_transform(X)

        with patch.object(hm_module, "KNNImputer", CapturingKNNImputer):
            handle_missing_run(self._write_csv(df), params, self.run_dir)

        assert captured.get("n_neighbors") == 3
