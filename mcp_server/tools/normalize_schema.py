# mcp_server/tools/normalize_schema.py
from __future__ import annotations
from typing import Any, Dict
from pathlib import Path
import re

from ._utils import ensure_dirs, read_raw, write_csv
from .generate_diff import run as diff_run
from .param_contracts import validate_params

"""
Tool: normalize_schema

Standardizes column names to clean snake_case.  Handles:
  - Emojis and non-ASCII characters  (📞Contact → contact)
  - Slash / backslash / pipe / @ as word separators  (Y/N → y_n)
  - camelCase splitting  (WeChat → we_chat)
  - Letter-digit boundaries  (SKU2026 → sku_2026)
  - Trailing / leading underscores  (remarks_ → remarks)
  - Repeated underscores collapsed to single
"""

def _to_snake(s: str) -> str:
    s = s.strip()
    # 1. Remove emojis and non-ASCII decorations but keep alphanumeric + common separators
    s = re.sub(r"[^\x00-\x7F]", " ", s)
    # 2. Treat slashes, @, and other common separators as word boundaries
    s = re.sub(r"[/@\\|&]", " ", s)
    # 3a. Split uppercase runs before a CamelCase word: "HTMLParser" → "HTML_Parser"
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    # 3b. Insert underscore at camelCase boundaries: "WeChat" → "We_Chat"
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", s)
    # 4. Insert underscore between letters and digits: "SKU2026" → "SKU_2026"
    s = re.sub(r"([A-Za-z])(\d)", r"\1_\2", s)
    s = re.sub(r"(\d)([A-Za-z])", r"\1_\2", s)
    # 5. Remove remaining special characters (keep alphanumeric, underscores, spaces, hyphens)
    s = re.sub(r"[^\w\s-]", "", s)
    # 6. Replace whitespace and hyphens with underscores
    s = re.sub(r"[\s-]+", "_", s)
    # 7. Collapse multiple underscores and strip leading/trailing
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    return s.lower()


def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    validate_params("normalize_schema", params)
    d = ensure_dirs(run_dir)
    df = read_raw(dataset_path)  # renaming only: every cell is kept as is

    rename_strategy = params.get("rename_strategy", "snake_case")
    if rename_strategy == "snake_case":
        df = df.rename(columns={c: _to_snake(c) for c in df.columns})

    out_path = Path(d["data_versions"]) / \
        (Path(dataset_path).stem + "__normalize_schema.csv")
    output_dataset_path = write_csv(df, out_path)

    diff = diff_run(dataset_path, output_dataset_path,
                    params={}, run_dir=run_dir)

    return {
        "output_dataset_path": output_dataset_path,
        "diff_path": diff["diff_path"],
    }
