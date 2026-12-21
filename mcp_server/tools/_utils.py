# mcp_server/tools/_utils.py
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs(run_dir: str) -> dict[str, Path]:
    run = Path(run_dir)
    data_versions = run / "data_versions"
    diffs = run / "diffs"
    reports = run / "reports"
    data_versions.mkdir(parents=True, exist_ok=True)
    diffs.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    return {"run": run, "data_versions": data_versions, "diffs": diffs, "reports": reports}


# --- Original values vs computation view (C2 / W2) ------------------------
#
# Data versions are rewritten from the *raw* view, so a cell no tool targets
# keeps its exact text (leading zeros, "NA", "1.50", unparseable values).
# Tools compute on the *typed* view and write back only the cells they change.

# "NA" can be a real category value (a region, a country code). It means "no
# value" only in a column that is otherwise numeric.
AMBIGUOUS_NULLS = frozenset({"NA"})
# pandas' default missing-value tokens, minus the ambiguous one ("" included)
NULL_TOKENS = frozenset(STR_NA_VALUES) - AMBIGUOUS_NULLS
_LEADING_ZERO = r"^\s*[+-]?0\d"
_BOOL_TEXT = {"True": True, "TRUE": True, "true": True,
              "False": False, "FALSE": False, "false": False}
# Same share profiling uses to call a text column "looks numeric"
_MOSTLY_NUMERIC = 0.75


def read_raw(dataset_path: str) -> pd.DataFrame:
    """Every cell as the text in the file; an empty cell is ""."""
    return pd.read_csv(dataset_path, dtype=str, keep_default_na=False)


def typed_view(raw: pd.DataFrame) -> pd.DataFrame:
    """Explicitly typed copy of a raw frame, for computing only.

    A column is numeric when every value that is not a missing token parses as
    a number and none is zero-padded (codes such as "00123" stay text).
    """
    view = {}
    for col in raw.columns:
        s = raw[col]
        null = s.isin(NULL_TOKENS)
        absent = null | s.isin(AMBIGUOUS_NULLS)
        rest = s[~absent]
        numbers = pd.to_numeric(rest, errors="coerce")
        if numbers.notna().all() and not rest.str.match(_LEADING_ZERO).any():
            view[col] = pd.to_numeric(s.mask(absent))
        elif not null.any() and s.isin(_BOOL_TEXT).all():
            view[col] = s.map(_BOOL_TEXT).astype(bool)
        else:
            view[col] = s.mask(null)
    return pd.DataFrame(view, columns=raw.columns, index=raw.index)


def read_csv(dataset_path: str) -> pd.DataFrame:
    """The typed view of a CSV (see typed_view)."""
    return typed_view(read_raw(dataset_path))


def numeric_values(series: pd.Series) -> pd.Series | None:
    """Float/int values of a typed-view column usable for numeric work.

    Returns None for text, boolean and zero-padded columns. A column that is
    mostly numbers counts; its other values are NaN here and stay untouched in
    the raw view.
    """
    if pd.api.types.is_bool_dtype(series):
        return None
    if pd.api.types.is_numeric_dtype(series):
        return series
    rest = series.dropna().astype(str)
    if rest.empty or rest.str.match(_LEADING_ZERO).any():
        return None
    if pd.to_numeric(rest, errors="coerce").notna().mean() < _MOSTLY_NUMERIC:
        return None
    return pd.to_numeric(series, errors="coerce")


def has_decimals(raw_column: pd.Series) -> bool:
    return bool(raw_column.str.contains(".", regex=False).any())


def cell_text(value, decimals: bool = True) -> str:
    """Text to write for a computed value."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer() and not decimals:
        return str(int(value))
    return str(value)


def _detect_header_row(path: str, max_scan: int = 20) -> int:
    """Auto-detect header row in an Excel file.

    Scans the first *max_scan* rows and returns the index of the row
    with the most non-null string cells — that's almost certainly the header.
    """
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]

    best_row, best_score = 0, 0
    for i, row in enumerate(ws.iter_rows(max_row=max_scan, values_only=True)):
        score = sum(1 for v in row if isinstance(v, str) and v.strip())
        if score > best_score:
            best_score = score
            best_row = i
    wb.close()
    return best_row


def read_excel(dataset_path: str) -> pd.DataFrame:
    """Read an Excel file, auto-detecting the header row."""
    header_row = _detect_header_row(dataset_path)
    df = pd.read_excel(
        dataset_path,
        header=header_row,
        engine="openpyxl",
        # keep text such as "NA" as it is; only empty cells are missing
        keep_default_na=False,
        na_values=[""],
    )
    # Drop fully-empty rows (common after title/spacer rows)
    df = df.dropna(how="all").reset_index(drop=True)
    # Drop unnamed columns (artifacts of merged cells)
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def read_tsv(dataset_path: str) -> pd.DataFrame:
    """Read a TSV (tab-separated) file."""
    return pd.read_csv(dataset_path, sep="\t", dtype=str, keep_default_na=False)


def read_json_file(dataset_path: str) -> pd.DataFrame:
    """Read .json — handles array-of-objects and single-object with array values."""
    raw = Path(dataset_path).read_text(encoding="utf-8")
    data = json.loads(raw)
    if isinstance(data, list):
        return pd.json_normalize(data)
    if isinstance(data, dict):
        # {"records": [...]} or {"data": [...]} — find the first list-valued key
        for _key, val in data.items():
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
                return pd.json_normalize(val)
        # Flat dict → single-row DataFrame
        return pd.json_normalize(data)
    raise ValueError(
        f"Cannot convert JSON to DataFrame: root type = {type(data).__name__}"
    )


def read_jsonl(dataset_path: str) -> pd.DataFrame:
    """Read JSON Lines (.jsonl / .ndjson)."""
    return pd.read_json(dataset_path, lines=True, dtype=False)


def read_parquet(dataset_path: str) -> pd.DataFrame:
    """Read a Parquet file."""
    return pd.read_parquet(dataset_path)


# Mapping: file suffix → reader function.
# Formats NOT in this dict (e.g. .csv) are passed through unchanged.
_READERS: dict[str, callable] = {
    ".xlsx": read_excel,
    ".xls": read_excel,
    ".tsv": read_tsv,
    ".tab": read_tsv,
    ".json": read_json_file,
    ".jsonl": read_jsonl,
    ".ndjson": read_jsonl,
    ".parquet": read_parquet,
}


def ingest_dataset(dataset_path: str, output_dir: str | None = None) -> str:
    """Convert any supported format to a pipeline-ready CSV.

    Supported: CSV (pass-through), Excel, TSV, JSON, JSONL, Parquet.
    If the input is already CSV or an unknown extension, returns it unchanged.
    """
    p = Path(dataset_path)
    suffix = p.suffix.lower()
    reader = _READERS.get(suffix)
    if reader is None:
        return dataset_path  # CSV or unknown → pass through

    df = reader(dataset_path)
    csv_name = p.stem + ".csv"
    out_dir = Path(output_dir) if output_dir else p.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / csv_name
    write_csv(df, csv_path)
    label = suffix.lstrip(".").upper()
    print(
        f"📄 Converted {label} → CSV: {csv_path}  "
        f"({len(df)} rows × {len(df.columns)} cols)",
        file=sys.stderr,  # stdout carries the MCP protocol
    )
    return str(csv_path)


def version_path(dirs: dict, dataset_path: str, op: str, params: dict) -> Path:
    """Where a tool writes its new version. The executor passes the round and
    step as `version_label`, so names do not grow with every step; a tool
    called on its own names it after its input."""
    stem = params.get("version_label") or Path(dataset_path).stem
    return Path(dirs["data_versions"]) / f"{stem}__{op}.csv"


def _atomic_replace(out_path: Path, write_fn) -> None:
    """
    Write via a same-directory temp file + os.replace(), so a reader (MAEDA,
    polling the filesystem) never observes a partially-written file — os.replace
    is atomic on POSIX and Windows as long as source and destination are on
    the same filesystem, which a same-directory temp file guarantees.
    write_fn(tmp_path) must fully write and close its own content.
    ECOSYSTEM_INTEGRATION_PLAN.md 附录 D C3: "MAEDA 不读半成品".
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_csv(df: pd.DataFrame, out_path: Path) -> str:
    _atomic_replace(out_path, lambda tmp: df.to_csv(tmp, index=False))
    return str(out_path)


def write_json(payload: dict, out_path: Path) -> str:
    _atomic_replace(
        out_path,
        lambda tmp: tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"),
    )
    return str(out_path)
