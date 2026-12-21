"""Additive per-column statistics (C6 / W4).

They go into the profile report and the profile_dataset response. They are
descriptive only: no quality judgement and no planner decision reads them, and
they are removed from the copy of the profile that the LLM planner sees.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from mcp_server.tools._utils import numeric_values

STATS_KEYS = ("numeric_summary", "low_frequency_values", "format_mismatch")

MAX_COLUMNS = 50          # columns summarised, in file order
MAX_CATEGORIES = 50       # a text column with more distinct values is not a category
MAX_GROUP_COLUMNS = 3     # category columns used to group a numeric column
MIN_GROUP_ROWS = 10       # smaller groups have no usable median
MAX_EXAMPLES = 5
MAX_TEXT = 80
LOW_SHARE = 0.01          # a category below this share of rows is "low frequency"
DOMINANT_SHARE = 0.9      # a shape must cover this much before others count as odd


def _number(value) -> float:
    return float(f"{float(value):.6g}")


def _text(value) -> str:
    return str(value)[:MAX_TEXT]


def _is_category(info: Dict[str, Any], series: pd.Series) -> bool:
    return (info["inferred_type"] == "object" and not info["looks_numeric"]
            and not info["looks_date"] and not info["is_identifier"]
            and 2 <= series.nunique() <= MAX_CATEGORIES)


def _outside_iqr(values: pd.Series, q1: float, q3: float, k: float) -> int:
    spread = q3 - q1
    return int(((values < q1 - k * spread) | (values > q3 + k * spread)).sum())


def _by_group(values: pd.Series, keys: pd.Series) -> Dict[str, Any]:
    """Distribution of |value / median of its group|."""
    grouped = values.groupby(keys.reindex(values.index))
    median = grouped.transform("median")
    usable = (grouped.transform("size") >= MIN_GROUP_ROWS) & (median != 0)
    ratio = (values[usable] / median[usable]).abs()
    out = {"group_by": keys.name, "groups": int(keys.reindex(ratio.index).nunique()),
           "rows": int(len(ratio))}
    if ratio.empty:
        return out
    top = ratio[ratio > 3].sort_values(ascending=False, kind="stable").head(MAX_EXAMPLES)
    out.update(
        p50=_number(ratio.quantile(0.5)), p99=_number(ratio.quantile(0.99)),
        max=_number(ratio.max()), over_3=int((ratio > 3).sum()),
        over_5=int((ratio > 5).sum()),
        examples=[{"value": _number(values[i]), "group": _text(keys[i]),
                   "ratio": _number(ratio[i])} for i in top.index])
    return out


def _numeric_summary(values: pd.Series, groups: List[pd.Series]) -> Dict[str, Any]:
    q = values.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    p99, top = q[0.99], values.max()
    spread = q[0.75] - q[0.25]
    return {
        "rows": int(len(values)), "sampling": "all finite numeric values",
        "min": _number(values.min()), "p1": _number(q[0.01]), "p50": _number(q[0.5]),
        "p99": _number(p99), "max": _number(top),
        "max_over_p99": _number(top / p99) if p99 > 0 else None,
        "negative_count": int((values < 0).sum()),
        # None when the quartiles coincide: every other value would count
        "outside_iqr": None if spread == 0 else {
            "k1.5": _outside_iqr(values, q[0.25], q[0.75], 1.5),
            "k3": _outside_iqr(values, q[0.25], q[0.75], 3)},
        "ratio_to_group_median": [_by_group(values, keys) for keys in groups],
    }


def _low_frequency(present: pd.Series) -> Dict[str, Any] | None:
    counts = present.value_counts()
    rare = counts[counts < LOW_SHARE * len(present)]
    if rare.empty:
        return None
    rarest = rare.sort_values(kind="stable").head(MAX_EXAMPLES)
    return {"rows": int(len(present)), "below_share": LOW_SHARE, "values": int(len(rare)),
            "examples": [{"value": _text(v), "rows": int(n)} for v, n in rarest.items()]}


def _shape(value: str) -> str:
    """"2024-01-05" -> "9-9-9", "East" -> "a"."""
    return re.sub(r"[^\W\d_]+", "a", re.sub(r"\d+", "9", value.strip()))


def _format_mismatch(present: pd.Series) -> Dict[str, Any] | None:
    counts = present.value_counts()
    shapes = pd.Series([_shape(str(v)) for v in counts.index], index=counts.index)
    per_shape = counts.groupby(shapes).sum().sort_values(ascending=False, kind="stable")
    share = per_shape.iloc[0] / len(present)
    if share < DOMINANT_SHARE or share == 1:
        return None
    odd = counts[shapes != per_shape.index[0]]
    return {"rows": int(len(present)), "dominant_shape": _text(per_shape.index[0]),
            "dominant_share": _number(share), "mismatched_rows": int(odd.sum()),
            "examples": [_text(v) for v in odd.index[:MAX_EXAMPLES]]}


def add_column_stats(df: pd.DataFrame, columns: List[Dict[str, Any]]) -> None:
    """Add the STATS_KEYS that apply to each entry of the profile's `columns`."""
    head = columns[:MAX_COLUMNS]
    groups = [df[c["name"]] for c in head
              if _is_category(c, df[c["name"]])][:MAX_GROUP_COLUMNS]
    for info in head:
        series = df[info["name"]]
        numbers = None if info["is_identifier"] else numeric_values(series)
        if numbers is not None:
            values = numbers[np.isfinite(numbers.to_numpy(dtype=float, na_value=np.nan))]
            if not values.empty:
                info["numeric_summary"] = _numeric_summary(values.astype(float), groups)
        if series.dtype != "object":
            continue
        present = series.dropna().astype(str)
        if present.empty:
            continue
        if _is_category(info, series):
            low = _low_frequency(present)
            if low:
                info["low_frequency_values"] = low
        odd = _format_mismatch(present)
        if odd:
            info["format_mismatch"] = odd
