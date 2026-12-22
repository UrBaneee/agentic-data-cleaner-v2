"""Which amounts were scaled by a power of ten (constraint contract "2", K9 (2)).

A unit price off by such a factor only nominates a row. The amount is repaired
when the amount being wrong is possible, the quantity being wrong is not, and
the row is not part of a change that sweeps its neighbours. Everything is
decided from the imported input, so it does not depend on which other steps ran.
"""
from __future__ import annotations

import re
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from mcp_server.tools._utils import AMBIGUOUS_NULLS, NULL_TOKENS
from mcp_server.tools.normalize_dates import parse_date

FACTORS = tuple(Decimal(f) for f in ("10", "100", "1000", "0.1", "0.01", "0.001"))
MARGIN = Decimal("1.5")   # how far past the group's quantities a quantity is impossible
WINDOW, BEFORE = 10, 5    # neighbouring rows looked at for a swept change
SWEPT = 3                 # candidates off the same way that, at half a window, stop repairs
_ABSENT = NULL_TOKENS | AMBIGUOUS_NULLS
_DAY_FIRST = re.compile(r"^\s*(\d{1,2})\s*[/\-.\s]")


def slack(rows: int) -> Decimal:
    """How far past the values seen in `rows` supporting rows a normal one may lie.

    A few rows understate their own range. The margin fades as they grow in
    number and never exceeds MARGIN, so a value the amount explanation accepts
    is never one the quantity test calls impossible.
    """
    return min(MARGIN, 1 + Decimal(2) / rows)


def places(text: str) -> int:
    """Digits after the point in a number's decimal form."""
    return max(0, -Decimal(text.strip()).as_tuple().exponent)


def only_amount(a: Decimal, f: Decimal, low: Decimal, high: Decimal,
                decimals: int) -> Optional[Decimal]:
    """The one amount, at the column's precision, that a cell reading `a` can
    have been before it was scaled by `f`, given that its unit price lay between
    `low` and `high` times the quantity. None when there is none or several.

    A cell with more decimals than the column lost nothing, so only a/f can have
    been meant. Otherwise the cell may have been rounded, and every amount that
    rounds to it is possible. Then a few rows may understate the range of their
    prices, so no second amount may come into it even if it were that much
    wider again.
    """
    # a file written from floating point can read 5590.599999999999 for 5590.6
    a = Decimal(format(float(a), ".15g"))
    unit = Decimal(1).scaleb(-decimals)
    half = unit / 2
    spread = high - low
    low, high = low - half, high + half
    if f > 1 or places(str(a)) > decimals:
        value = a / f
        if value != value.quantize(unit) or not low <= value <= high:
            return None
        return value.quantize(unit)
    def possible(bottom: Decimal, top: Decimal) -> range:
        """Those that round to the cell, between `bottom` and `top`, in units."""
        first = (max(bottom, (a - half) / f) / unit).to_integral_value(rounding=ROUND_CEILING)
        last = (min(top, (a + half) / f) / unit).to_integral_value(rounding=ROUND_FLOOR)
        return range(int(first), int(last) + 1)

    seen = possible(low, high)
    if len(seen) != 1 or len(possible(low - spread, high + spread)) != 1:
        return None
    return (seen[0] * unit).quantize(unit)


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _day_first(texts: List[str]) -> bool:
    """Day first when any value cannot be read month first."""
    return any(int(m.group(1)) > 12 for m in map(_DAY_FIRST.match, texts) if m)


def _stamp(text: str, dayfirst: bool) -> Optional[int]:
    """One cell's time as a sortable number, None where it does not parse."""
    stamp = parse_date(text, dayfirst)
    if pd.isna(stamp):
        return None
    return (stamp.tz_convert(None) if stamp.tzinfo else stamp).value


def _times(texts: List[str]) -> Dict[str, Optional[int]]:
    present = [t for t in dict.fromkeys(texts) if t not in _ABSENT]
    dayfirst = _day_first(present)
    out: Dict[str, Optional[int]] = dict.fromkeys(texts)
    out.update((t, _stamp(t, dayfirst)) for t in present)
    return out


def _is_time(texts: List[str]) -> bool:
    """More than half of the non-missing cells hold a digit and parse as a time."""
    present = [t for t in texts if t not in _ABSENT]
    dated = [t for t in present if any(ch.isdigit() for ch in t)]
    spare = len(dated) - (len(present) // 2 + 1)  # failures that still leave a majority
    dayfirst = _day_first(dated)
    seen: Dict[str, Optional[int]] = {}
    for text in dated:
        if text not in seen:
            seen[text] = _stamp(text, dayfirst)
        if seen[text] is None:
            spare -= 1
            if spare < 0:
                return False  # stops a column of IDs from being parsed to the end
    return spare >= 0


def repairs(data: pd.DataFrame, rule: Dict[str, Any], check: Dict[str, Any],
            dimensions: Sequence[str], times: Sequence[str], numeric: Sequence[str],
            decimals: int, quantity_decimals: int, rows: pd.DataFrame,
            label: Callable[[str], pd.Series]) -> Dict[int, str]:
    """{input row: repaired amount text} for one checked, unambiguous rule.

    `dimensions` and `times` are the columns the intent gave those roles. Other
    non-numeric columns are looked at too, so that the protection against swept
    changes does not rest on what the caller listed. `data` holds the amounts
    and quantities as read, `rows` the imported text, and `label` gives a
    column's cells as group labels.
    """
    amount_text = data[rule["amount_column"]].tolist()
    quantity_text = data[rule["quantity_column"]].tolist()
    amount = pd.to_numeric(data[rule["amount_column"]], errors="coerce").to_numpy()
    quantity = pd.to_numeric(data[rule["quantity_column"]], errors="coerce").to_numpy()

    # rows that are identical cell for cell are one row
    first: Dict[tuple, int] = {}
    same = [first.setdefault(row, i)
            for i, row in enumerate(rows.itertuples(index=False, name=None))]

    checked = [int(i) for i in check["price"].index if same[i] == i]
    ratio = (check["price"] / check["median"]).to_dict()
    flagged = {int(i) for i in check["flagged"]}
    factor: Dict[int, Decimal] = {}  # candidates and their one factor
    for i in checked:
        if i not in flagged:
            continue
        matches = [f for f in FACTORS
                   if abs(ratio[i] / float(f) - 1) <= rule["relative_tolerance"]]
        if len(matches) == 1:
            factor[i] = matches[0]
    if not factor:
        return {}

    groups: Dict[tuple, List[int]] = {}
    by = [label(c).tolist() for c in rule["group_by"]]
    for i in checked:
        groups.setdefault(tuple(column[i] for column in by), []).append(i)

    text_columns = [c for c in data.columns if c not in numeric]
    times = list(dict.fromkeys(
        [*times, *(c for c in text_columns if c not in times and _is_time(data[c].tolist()))]))
    dimensions = list(dict.fromkeys(
        [*dimensions, *(c for c in text_columns if c not in times)]))
    stamps = {}
    for column in times:
        of = _times(data[column].tolist())
        stamps[column] = [of[t] for t in data[column]]
    cells = {column: label(column).tolist() for column in dimensions}

    everywhere: Dict[tuple, List[int]] = {}  # (column, value) -> rows of the whole table
    for column in dimensions:
        for i in checked:
            if cells[column][i] != "":
                everywhere.setdefault((column, cells[column][i]), []).append(i)
    ordered: Dict[tuple, tuple] = {}

    def window(name: tuple, rows: List[int], time: Optional[str], row: int) -> List[int]:
        if time is None or stamps[time][row] is None:
            return rows
        if (name, time) not in ordered:
            order = sorted((i for i in rows if stamps[time][i] is not None),
                           key=lambda i: (stamps[time][i], i))
            ordered[name, time] = (order, {i: n for n, i in enumerate(order)})
        order, position = ordered[name, time]
        start = max(0, min(position[row] - BEFORE, len(order) - WINDOW))
        return order[start:start + WINDOW]

    found: Dict[int, str] = {}
    for key, members in groups.items():
        wanted = [i for i in members if i in factor]
        if not wanted:
            continue
        # refunds say nothing about what a positive amount can be
        support = [i for i in members if i not in flagged and amount[i] > 0]
        if len(support) < rule["min_group_rows"]:
            continue
        qmin, qmax = _dec(quantity[support].min()), _dec(quantity[support].max())
        amin, amax = _dec(amount[support].min()), _dec(amount[support].max())
        k = slack(len(support))
        prices = check["price"].loc[support]
        cheapest, dearest = _dec(prices.min()), _dec(prices.max())

        local: Dict[tuple, List[int]] = {}  # (column, value) -> rows of this group
        for column in dimensions:
            for i in members:
                if cells[column][i] != "":
                    local.setdefault((column, cells[column][i]), []).append(i)

        def swept(row: int) -> bool:
            slices = [(("group", key), members)]
            for column in dimensions:
                value = (column, cells[column][row])
                if value[1] != "":
                    slices.append((("in", key, value), local[value]))
                    slices.append((("all", value), everywhere[value]))
            up = factor[row] > 1
            for name, rows in slices:
                if len(rows) < SWEPT:
                    continue
                for time in times or [None]:
                    near = window(name, rows, time, row)
                    count = sum(i in factor and (factor[i] > 1) == up for i in near)
                    if count >= SWEPT and 2 * count >= len(near):
                        return True
            return False

        for row in wanted:
            f = factor[row]
            if not amount[row] > 0:
                continue
            try:
                a = Decimal(amount_text[row].strip())
                q = Decimal(quantity_text[row].strip())
                q_places = places(quantity_text[row])
            except InvalidOperation:
                continue
            fixed = a / f
            # The amount can be the wrong one. The margin is only on the side away
            # from where a wrong quantity would put the row: for an amount too
            # large, that would be a quantity below those seen, and the reverse.
            low, high = (1, k) if f > 1 else (k, 1)
            if not (qmin <= q * low and q <= qmax * high
                    and amin <= fixed * low and fixed <= amax * high):
                continue
            # the quantity cannot
            if f > 1:
                half = Decimal(5).scaleb(-q_places - 1)
                if not (q - half) * f > MARGIN * qmax:
                    continue
            else:
                other = q * f
                if not (places(format(other.normalize(), "f")) > quantity_decimals
                        or other * MARGIN < qmin):
                    continue
            if swept(row):
                continue
            # and the file must say which amount it was, not only which factor
            value = only_amount(a, f, cheapest * q, dearest * q, decimals)
            if value is None:
                continue
            found[row] = format(value, "f")

    # identical rows share the decision
    out = {i: found[r] for i, r in enumerate(same) if r in found}
    return dict(sorted(out.items()))
