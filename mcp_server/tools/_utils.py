# mcp_server/tools/_utils.py
from __future__ import annotations

import os
import uuid
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd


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


def read_csv(dataset_path: str) -> pd.DataFrame:
    return pd.read_csv(dataset_path)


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
    return pd.read_csv(dataset_path, sep="\t")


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
    return pd.read_json(dataset_path, lines=True)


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
        f"({len(df)} rows × {len(df.columns)} cols)"
    )
    return str(csv_path)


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
