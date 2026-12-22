"""How the unit-price rule reads the imported input (constraint contract "2", K8).

Reading changes no cell. Amounts and quantities are read as the numbers their
text says, and labels that differ only in case or spaces are one group.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Mapping, Sequence, Set, Tuple

import pandas as pd

from mcp_server.tools._utils import AMBIGUOUS_NULLS, NULL_TOKENS
from mcp_server.tools.number_text import PLACEHOLDERS, convert_column

_ABSENT = NULL_TOKENS | AMBIGUOUS_NULLS
# stands for a cell that reads as no one number
NO_NUMBER = "?"


def blank(texts: pd.Series) -> pd.Series:
    """Cells of an amount column that hold no value, placeholders included."""
    return texts.isin(_ABSENT) | texts.str.strip().str.lower().isin(PLACEHOLDERS)


def amounts(texts: pd.Series) -> pd.Series:
    """Each cell as a plain number, "" for no value, NO_NUMBER for two readings."""
    found = convert_column(texts.tolist())
    out = texts.map(found["converted"]).where(lambda s: s.notna(), texts)
    out = out.mask(texts.isin(found["blanked"]), "")
    return out.mask(texts.isin(found["unresolved"]), NO_NUMBER)


def _state(texts: pd.Series):
    """The column read as it stands: (the reading, cells it reads as a number or
    a placeholder but that are not written so, cells that read as no one number)."""
    found = convert_column(texts.tolist())
    pending = texts.isin(found["converted"]) | texts.isin(found["blanked"])
    plain = pd.to_numeric(texts, errors="coerce").notna()
    unsure = texts.isin(found["unresolved"]) | (~plain & ~pending & (texts != ""))
    return found, pending, unsure


def rewritten(before: pd.Series, after: pd.Series) -> Tuple[int, int]:
    """Of the input cells that are numbers written as text or placeholder words:
    how many are now written as they read, (as a number, as blank). A blanked
    cell that was then filled still counts as blanked."""
    found = _state(before)[0]
    _, pending, unsure = _state(after)
    done = ~(pending | unsure).to_numpy()  # blank or one plain number
    done &= before.to_numpy() != after.to_numpy()
    return (int((done & before.isin(found["converted"]).to_numpy()).sum()),
            int((done & before.isin(found["blanked"]).to_numpy()).sum()))


def open_cells(texts: pd.Series) -> Tuple[int, int]:
    """(unresolved, unconverted): cells with two readings or none, and cells
    that have one reading but are not yet written that way."""
    _, pending, unsure = _state(texts)
    return int(unsure.sum()), int((pending & ~unsure).sum())


def declared_values(glossary: Any) -> Dict[str, Set[str]]:
    """{column: values the request's glossary lists for it}."""
    out: Dict[str, Set[str]] = {}
    for entry in glossary if isinstance(glossary, list) else []:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("column"), str):
            continue
        listed = entry.get("value_semantics")
        if not isinstance(listed, list) or not all(isinstance(i, Mapping) for i in listed):
            continue  # declares nothing
        for item in listed:
            if "value" in item:
                out.setdefault(entry["column"], set()).add(str(item["value"]))
    return out


def _folded(texts: pd.Series) -> pd.Series:
    return texts.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()


def labels(texts: pd.Series, declared: Sequence[str] = ()) -> pd.Series:
    """Each cell as a group label: case and spacing do not tell labels apart,
    unless the request declares two such spellings as different values."""
    folded = _folded(texts)
    if not declared:
        return folded
    counts = Counter(_folded(pd.Series(list(declared), dtype=object)))
    apart = {label for label, spellings in counts.items() if spellings > 1}
    return folded.where(~folded.isin(apart), texts)
