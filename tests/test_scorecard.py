"""test_scorecard.py — Unit tests for generate_scorecard."""
from __future__ import annotations

import json
import os
import pytest
from pathlib import Path

from mcp_server.tools.generate_scorecard import (
    run as scorecard_run,
    _score01_improve,
    _score01_preserve,
)


# ---------------------------------------------------------------------------
# Scoring function tests
# ---------------------------------------------------------------------------


class TestScore01Improve:
    """Tests for the _score01_improve scoring function."""

    def test_improved(self):
        assert _score01_improve(0.5, 0.3) == 1.0

    def test_same(self):
        assert _score01_improve(0.5, 0.5) == 1.0

    def test_worsened_50pct(self):
        assert _score01_improve(0.2, 0.3) == pytest.approx(0.0, abs=1e-9)

    def test_worsened_partial(self):
        score = _score01_improve(0.4, 0.5)  # +25% relative
        assert 0.0 < score < 1.0

    def test_before_zero(self):
        assert _score01_improve(0.0, 0.0) == 1.0

    def test_before_zero_after_positive(self):
        assert _score01_improve(0.0, 0.1) == 0.5


class TestScore01Preserve:
    """Tests for the _score01_preserve scoring function."""

    def test_no_loss(self):
        assert _score01_preserve(1000, 1000) == 1.0

    def test_gained_rows(self):
        # More rows after than before — still perfect
        assert _score01_preserve(1000, 1050) == 1.0

    def test_lost_20pct(self):
        assert _score01_preserve(1000, 800) == 0.0

    def test_lost_10pct(self):
        score = _score01_preserve(1000, 900)
        assert score == pytest.approx(0.5)

    def test_before_zero(self):
        assert _score01_preserve(0, 0) == 1.0


# ---------------------------------------------------------------------------
# Full scorecard run tests
# ---------------------------------------------------------------------------


def _make_profile(
    row_count=100,
    columns=None,
    dup_ratio=0.0,
    outlier_ratio=0.0,
):
    """Helper to build a minimal profile dict."""
    if columns is None:
        columns = [
            {"name": "a", "inferred_type": "int64", "null_ratio": 0.0,
             "unique_ratio": 1.0, "looks_numeric": True},
            {"name": "b", "inferred_type": "object", "null_ratio": 0.1,
             "unique_ratio": 0.5, "looks_numeric": False},
        ]
    return {
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "duplicates": {
            "method": "exact_row",
            "duplicate_row_count": int(dup_ratio * row_count),
            "duplicate_row_ratio": dup_ratio,
        },
        "outliers": {
            "method": "iqr",
            "outlier_row_count": int(outlier_ratio * row_count),
            "outlier_row_ratio": outlier_ratio,
        },
    }


class TestScorecardRun:
    """Integration tests for the full scorecard run."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.run_dir = str(tmp_path / "run")
        os.makedirs(os.path.join(self.run_dir, "reports"), exist_ok=True)
        self.tmp_path = tmp_path
        yield

    def _write_profile(self, profile: dict, name: str) -> str:
        path = self.tmp_path / name
        path.write_text(json.dumps(profile), encoding="utf-8")
        return str(path)

    def test_basic_scorecard(self):
        """Scorecard runs and produces expected structure."""
        before = _make_profile(row_count=100, dup_ratio=0.05, outlier_ratio=0.2)
        after = _make_profile(row_count=100, dup_ratio=0.0, outlier_ratio=0.15)

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        sc = result["scorecard"]

        # 4 scored metrics
        assert "missing_mean_null_ratio" in sc["metrics"]
        assert "duplicate_row_ratio" in sc["metrics"]
        assert "outlier_row_ratio" in sc["metrics"]
        assert "row_count_preservation" in sc["metrics"]

        # Diagnostics
        assert "type_consistency" in sc["diagnostics"]
        assert "column_level_missing" in sc["diagnostics"]

        # Overall
        assert 0.0 <= sc["overall_score_0to1"] <= 1.0

    def test_row_count_preservation_scored(self):
        """Row loss is reflected in scorecard."""
        before = _make_profile(row_count=1000)
        after = _make_profile(row_count=850)  # lost 15%

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        row_metric = result["scorecard"]["metrics"]["row_count_preservation"]
        assert row_metric["before"] == 1000
        assert row_metric["after"] == 850
        assert row_metric["rows_lost"] == 150
        assert row_metric["score_0to1"] < 1.0
        assert row_metric["score_0to1"] > 0.0

    def test_no_row_loss_perfect_score(self):
        """No row loss = 1.0 preservation score."""
        before = _make_profile(row_count=500)
        after = _make_profile(row_count=500)

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        assert result["scorecard"]["metrics"]["row_count_preservation"]["score_0to1"] == 1.0

    def test_type_consistency_diagnostic(self):
        """Type consistency counts object-but-numeric columns."""
        before_cols = [
            {"name": "x", "inferred_type": "object", "null_ratio": 0.0,
             "unique_ratio": 1.0, "looks_numeric": True},
            {"name": "y", "inferred_type": "object", "null_ratio": 0.0,
             "unique_ratio": 0.5, "looks_numeric": True},
            {"name": "z", "inferred_type": "int64", "null_ratio": 0.0,
             "unique_ratio": 0.5, "looks_numeric": True},
        ]
        after_cols = [
            {"name": "x", "inferred_type": "int64", "null_ratio": 0.0,
             "unique_ratio": 1.0, "looks_numeric": True},
            {"name": "y", "inferred_type": "int64", "null_ratio": 0.0,
             "unique_ratio": 0.5, "looks_numeric": True},
            {"name": "z", "inferred_type": "int64", "null_ratio": 0.0,
             "unique_ratio": 0.5, "looks_numeric": True},
        ]
        before = _make_profile(columns=before_cols)
        after = _make_profile(columns=after_cols)

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        tc = result["scorecard"]["diagnostics"]["type_consistency"]
        assert tc["before"] == 2  # x, y were object+looks_numeric
        assert tc["after"] == 0
        assert tc["delta"] == -2

    def test_column_level_missing_detail(self):
        """Column-level detail shows improved and unchanged columns."""
        before_cols = [
            {"name": "a", "inferred_type": "int64", "null_ratio": 0.3,
             "unique_ratio": 1.0, "looks_numeric": True},
            {"name": "b", "inferred_type": "object", "null_ratio": 0.0,
             "unique_ratio": 0.5, "looks_numeric": False},
        ]
        after_cols = [
            {"name": "a", "inferred_type": "int64", "null_ratio": 0.05,
             "unique_ratio": 1.0, "looks_numeric": True},
            {"name": "b", "inferred_type": "object", "null_ratio": 0.0,
             "unique_ratio": 0.5, "looks_numeric": False},
        ]
        before = _make_profile(columns=before_cols)
        after = _make_profile(columns=after_cols)

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        cm = result["scorecard"]["diagnostics"]["column_level_missing"]
        assert cm["columns_improved"] == 1
        assert cm["columns_worsened"] == 0
        assert cm["top_improved"][0]["column"] == "a"

    def test_overall_is_mean_of_four(self):
        """Overall score is the mean of the 4 scored metrics."""
        before = _make_profile(row_count=100, dup_ratio=0.0, outlier_ratio=0.0)
        after = _make_profile(row_count=100, dup_ratio=0.0, outlier_ratio=0.0)

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        sc = result["scorecard"]
        scores = [
            sc["metrics"]["missing_mean_null_ratio"]["score_0to1"],
            sc["metrics"]["duplicate_row_ratio"]["score_0to1"],
            sc["metrics"]["outlier_row_ratio"]["score_0to1"],
            sc["metrics"]["row_count_preservation"]["score_0to1"],
        ]
        expected = round(sum(scores) / 4, 4)
        assert sc["overall_score_0to1"] == expected

    def test_scorecard_file_written(self):
        """Scorecard JSON file is created on disk."""
        before = _make_profile()
        after = _make_profile()

        result = scorecard_run(
            params={
                "before_profile_path": self._write_profile(before, "before.json"),
                "after_profile_path": self._write_profile(after, "after.json"),
            },
            run_dir=self.run_dir,
        )
        assert Path(result["scorecard_path"]).exists()
        on_disk = json.loads(Path(result["scorecard_path"]).read_text())
        assert "metrics" in on_disk
        assert "diagnostics" in on_disk
