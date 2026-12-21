"""Which input row each output row came from (C3; response key `row_map`).

Row numbers are 0-based data rows of the imported input and of the cleaned
file. A tool that removes rows says which rows it kept (`row_alignment`); every
other data-changing tool edits rows in place. When neither holds there is no
map: a guess is worse than none.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.contracts.plan import DATA_MUTATING_TOOLS
from mcp_server.tools._utils import read_raw, write_json

ROW_MAP_VERSION = "1"


class RowTracker:
    def __init__(self, input_path: str):
        self.path = input_path  # the version the positions describe
        self.input_rows = len(read_raw(input_path))
        self.positions: List[int] = list(range(self.input_rows))  # row -> input row
        self.removed: List[Dict[str, Any]] = []
        self.lost: Optional[str] = None  # why there is no map

    def observe(self, tool: str, step: str, before_path: str, after_path: str,
                alignment: Optional[Dict[str, Any]]) -> None:
        """Follow one new version."""
        if self.lost:
            return
        if before_path != self.path or tool not in DATA_MUTATING_TOOLS:
            self.lost = f"{tool} did not build on the previous version"
            return
        rows = len(read_raw(after_path))
        if alignment is None:
            if rows != len(self.positions):
                self.lost = f"{tool} changed the row count without saying which rows"
        else:
            kept = alignment["kept"]
            matches = alignment.get("duplicate_of")
            increasing = all(a < b for a, b in zip(kept, kept[1:]))
            if (len(kept) != rows or not increasing
                    or (kept and not 0 <= kept[0] <= kept[-1] < len(self.positions))):
                self.lost = f"{tool} reported rows that do not fit its output"
                return
            survivors = set(kept)
            matched = dict(matches or [])
            for row in range(len(self.positions)):
                if row in survivors:
                    continue
                other = matched.get(row)
                if alignment["reason"] == "duplicate" and other not in survivors:
                    self.lost = f"{tool} could not say which row a duplicate matched"
                    return
                self.removed.append({
                    "input_row": self.positions[row], "reason": alignment["reason"],
                    "duplicate_of": None if other is None else self.positions[other],
                    "match": alignment.get("match"), "step": step})
            self.positions = [self.positions[i] for i in kept]
        self.path = after_path

    def write(self, output_path: str, path: Path) -> Optional[Dict[str, str]]:
        """{path, sha256, kind}, or None when the rows cannot be told apart."""
        if self.lost or output_path != self.path:
            return None
        # A kept row that was itself removed later as a duplicate passes its
        # copies on to the row it matched.
        replaced = {r["input_row"]: r["duplicate_of"] for r in self.removed
                    if r["duplicate_of"] is not None}
        removed = []
        for record in self.removed:
            other = record["duplicate_of"]
            while other in replaced:
                other = replaced[other]
            removed.append({**record, "duplicate_of": other})
        kind = "rows_removed" if removed else "identity"
        write_json({"row_map_version": ROW_MAP_VERSION, "kind": kind,
                    "input_rows": self.input_rows, "output_rows": len(self.positions),
                    "output_to_input": self.positions,
                    "removed": sorted(removed, key=lambda r: r["input_row"])}, path)
        return {"path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "kind": kind}
