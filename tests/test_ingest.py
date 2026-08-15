"""test_ingest.py — Tests for multi-format ingest_dataset()."""
from __future__ import annotations

import json
import pandas as pd
import pytest
from pathlib import Path

from mcp_server.tools._utils import ingest_dataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Carol"],
        "age": [30, 25, 35],
        "score": [88.5, 92.0, 76.3],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIngestDataset:
    """Tests for ingest_dataset() across all supported formats."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.tmp = tmp_path
        self.out_dir = str(tmp_path / "ingested")
        self.df = _sample_df()
        yield

    def _read_result(self, csv_path: str) -> pd.DataFrame:
        return pd.read_csv(csv_path)

    # --- CSV passthrough ---

    def test_csv_passthrough(self):
        """CSV files should be returned as-is (no conversion)."""
        csv_path = self.tmp / "data.csv"
        self.df.to_csv(csv_path, index=False)

        result = ingest_dataset(str(csv_path), output_dir=self.out_dir)
        assert result == str(csv_path)

    # --- TSV ---

    def test_tsv_converts_to_csv(self):
        """TSV file should be converted to CSV with correct content."""
        tsv_path = self.tmp / "data.tsv"
        self.df.to_csv(tsv_path, sep="\t", index=False)

        result = ingest_dataset(str(tsv_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        assert Path(result).exists()

        out_df = self._read_result(result)
        assert list(out_df.columns) == ["name", "age", "score"]
        assert len(out_df) == 3
        assert out_df["name"].tolist() == ["Alice", "Bob", "Carol"]

    def test_tab_extension(self):
        """.tab extension should also be treated as TSV."""
        tab_path = self.tmp / "data.tab"
        self.df.to_csv(tab_path, sep="\t", index=False)

        result = ingest_dataset(str(tab_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        out_df = self._read_result(result)
        assert len(out_df) == 3

    # --- JSON ---

    def test_json_array_converts(self):
        """JSON array of objects should convert to CSV."""
        json_path = self.tmp / "data.json"
        records = self.df.to_dict(orient="records")
        json_path.write_text(json.dumps(records), encoding="utf-8")

        result = ingest_dataset(str(json_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        assert Path(result).exists()

        out_df = self._read_result(result)
        assert list(out_df.columns) == ["name", "age", "score"]
        assert len(out_df) == 3

    def test_json_nested_converts(self):
        """JSON with nested array under a key should convert to CSV."""
        json_path = self.tmp / "data.json"
        records = self.df.to_dict(orient="records")
        wrapper = {"metadata": {"source": "test"}, "data": records}
        json_path.write_text(json.dumps(wrapper), encoding="utf-8")

        result = ingest_dataset(str(json_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        out_df = self._read_result(result)
        assert len(out_df) == 3
        assert "name" in out_df.columns

    # --- JSONL ---

    def test_jsonl_converts(self):
        """JSONL (one JSON object per line) should convert to CSV."""
        jsonl_path = self.tmp / "data.jsonl"
        lines = [json.dumps(row) for row in self.df.to_dict(orient="records")]
        jsonl_path.write_text("\n".join(lines), encoding="utf-8")

        result = ingest_dataset(str(jsonl_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        assert Path(result).exists()

        out_df = self._read_result(result)
        assert list(out_df.columns) == ["name", "age", "score"]
        assert len(out_df) == 3

    def test_ndjson_extension(self):
        """.ndjson extension should also be treated as JSONL."""
        ndjson_path = self.tmp / "data.ndjson"
        lines = [json.dumps(row) for row in self.df.to_dict(orient="records")]
        ndjson_path.write_text("\n".join(lines), encoding="utf-8")

        result = ingest_dataset(str(ndjson_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        out_df = self._read_result(result)
        assert len(out_df) == 3

    # --- Parquet ---

    def test_parquet_converts(self):
        """Parquet file should convert to CSV."""
        parquet_path = self.tmp / "data.parquet"
        self.df.to_parquet(parquet_path, index=False)

        result = ingest_dataset(str(parquet_path), output_dir=self.out_dir)
        assert result.endswith(".csv")
        assert Path(result).exists()

        out_df = self._read_result(result)
        assert list(out_df.columns) == ["name", "age", "score"]
        assert len(out_df) == 3
        assert out_df["age"].tolist() == [30, 25, 35]

    # --- Unknown extension ---

    def test_unknown_extension_passthrough(self):
        """Unknown extensions should be returned as-is (no conversion)."""
        weird_path = self.tmp / "data.weird"
        weird_path.write_text("some content", encoding="utf-8")

        result = ingest_dataset(str(weird_path), output_dir=self.out_dir)
        assert result == str(weird_path)
