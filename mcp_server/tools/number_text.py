"""Amounts written as text: currency marks, separators, accounting negatives.

A cell is converted only when it has one reading, and the number written is the
number meant: digits are never rounded and currencies are never converted.
What could mean two things stays as it is and is counted.
"""
from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Optional, Sequence

import pandas as pd

from ._utils import AMBIGUOUS_NULLS, NULL_TOKENS

_ABSENT = NULL_TOKENS | AMBIGUOUS_NULLS
# words that stand for "no value" in a column of numbers, compared in lower case
PLACEHOLDERS = frozenset({
    "n/a", "na", "n.a.", "n/d", "null", "none", "nil", "nan", "-", "--", "---",
    "\u2013", "\u2014", ".", "?", "??", "missing", "unknown", "tbd", "tba",
    "not available", "not applicable", "no data", "blank", "empty", "(blank)",
    "#n/a", "#value!", "#ref!", "#div/0!", "\u65e0", "\u6682\u65e0", "\u7f3a\u5931",
})
_SHARE = 0.75  # of a column's values that must read as numbers, as in profiling

# mark -> currency. A bare "$" counts as USD; a column naming two currencies is
# left alone, so "$" beside "CAD" is not guessed to be Canadian.
_CURRENCIES = {
    "$": "usd", "US$": "usd", "USD": "usd", "CA$": "cad", "C$": "cad", "CAD": "cad",
    "A$": "aud", "AU$": "aud", "AUD": "aud", "HK$": "hkd", "HKD": "hkd", "NT$": "twd",
    "TWD": "twd", "NZ$": "nzd", "NZD": "nzd", "S$": "sgd", "SGD": "sgd", "R$": "brl",
    "BRL": "brl", "MXN": "mxn", "\u20ac": "eur", "EUR": "eur", "\u00a3": "gbp",
    "GBP": "gbp", "\u00a5": "yen", "\uffe5": "yen", "CNY": "cny", "RMB": "cny",
    "\u5143": "cny", "JPY": "jpy", "\u20b9": "inr", "INR": "inr", "Rs.": "inr",
    "Rs": "inr", "\u20a9": "krw", "KRW": "krw", "CHF": "chf", "SEK": "sek", "NOK": "nok",
    "DKK": "dkk", "ZAR": "zar", "THB": "thb", "\u0e3f": "thb", "\u20bd": "rub",
    "\u20ba": "try", "\u20ab": "vnd", "\u20aa": "ils",
}
_BY_UPPER = {mark.upper(): code for mark, code in _CURRENCIES.items()}
_MARK = "|".join(re.escape(m) for m in sorted(_CURRENCIES, key=len, reverse=True))
_CELL = re.compile(
    rf"(?P<s1>[+-])?\s*(?P<c1>{_MARK})?\s*(?P<s2>[+-])?\s*"
    rf"(?P<body>\d(?:[\d .,'\u2019_]*\d)?|\.\d+)"
    rf"\s*(?P<s3>-)?\s*(?P<c2>{_MARK})?", re.IGNORECASE)
_PAREN = re.compile(r"([^()]*)\(([^()]*)\)([^()]*)")
_SPACES = re.compile(r"[\u00a0\u2009\u202f\t]")


class Reading(NamedTuple):
    negative: bool
    whole: str                 # digits before the decimal mark
    fraction: str              # digits after it
    shows: Optional[str]       # the decimal mark this cell proves, "." or ","
    either: Optional[str]      # the mark that may be a decimal or a thousands mark
    currency: Optional[str]


def _grouped(text: str, mark: str) -> Optional[str]:
    """The digits of an integer written in groups with `mark`, else None."""
    m = re.escape(mark)
    western = rf"\d{{1,3}}(?:{m}\d{{3}})+"
    indian = r"\d{1,2}(?:,\d{2})*,\d{3}" if mark == "," else r"(?!)"
    if re.fullmatch(western, text) or re.fullmatch(indian, text):
        return text.replace(mark, "")
    return None


def _body(body: str):
    """(whole, fraction, shows, either) for the digits and separators."""
    loose = [c for c in (" ", "'", "\u2019", "_") if c in body]
    if loose:  # a space or apostrophe can only separate thousands
        m = re.fullmatch(r"([\d '\u2019_]+?)(?:([.,])(\d+))?", body)
        if len(loose) > 1 or not m:
            return None
        whole = _grouped(m.group(1), loose[0])
        if whole is None:
            return None
        return whole, m.group(3) or "", m.group(2), None
    marks = [c for c in body if c in ".,"]
    if not marks:
        return body, "", None, None
    if len(set(marks)) == 2:
        decimal = marks[-1]
        head, _, fraction = body.rpartition(decimal)
        whole = _grouped(head, "," if decimal == "." else ".")
        if whole is None or not fraction:
            return None
        return whole, fraction, decimal, None
    mark = marks[0]
    if len(marks) > 1:
        whole = _grouped(body, mark)
        return None if whole is None else (whole, "", "," if mark == "." else ".", None)
    whole, _, fraction = body.partition(mark)
    if len(fraction) == 3 and 1 <= len(whole) <= 3 and whole != "0":
        return whole, fraction, None, mark
    return whole, fraction, mark, None


def read_number(text: str) -> Optional[Reading]:
    """One cell's reading, None when it is not a number in any of these forms."""
    s = _SPACES.sub(" ", text).replace("\u2212", "-").strip()
    bracketed = _PAREN.fullmatch(s)
    if bracketed:
        s = "".join(bracketed.groups()).strip()
    m = _CELL.fullmatch(s)
    if not m:
        return None
    signs = [x for x in m.group("s1", "s2", "s3") if x]
    codes = {_BY_UPPER[x.upper()] for x in m.group("c1", "c2") if x}
    if len(signs) + bool(bracketed) > 1 or len(codes) > 1:
        return None
    parts = _body(m.group("body"))
    if parts is None:
        return None
    whole, fraction, shows, either = parts
    if len(whole) > 1 and whole.startswith("0"):
        return None  # a zero-padded code
    negative = bool(bracketed) or "-" in signs
    return Reading(negative, whole or "0", fraction, shows, either,
                   codes.pop() if codes else None)


def is_placeholder(text: str) -> bool:
    return text.strip().lower() in PLACEHOLDERS


def _plain(texts: pd.Series) -> pd.Series:
    return pd.to_numeric(texts, errors="coerce").notna()


def mostly_numbers(column: pd.Series) -> bool:
    """Whether a column of raw text holds numbers, however they are written."""
    present = column[~column.isin(_ABSENT)]
    present = present[~present.str.strip().str.lower().isin(PLACEHOLDERS)]
    if present.empty or present.str.match(r"^\s*[+-]?0\d").any():
        return False
    values = present.value_counts()
    read = _plain(pd.Series(values.index, index=values.index, dtype=object))
    for text in read.index[~read]:
        read[text] = read_number(text) is not None
    return bool(values[read].sum() >= _SHARE * values.sum())


def _text(reading: Reading, decimal: Optional[str]) -> str:
    whole, fraction = reading.whole, reading.fraction
    if reading.either and reading.either != decimal:  # it separated thousands
        whole, fraction = whole + fraction, ""
    sign = "-" if reading.negative and (whole + fraction).strip("0") else ""
    return sign + whole + ("." + fraction if fraction else "")


def convert_column(values: Sequence[str]) -> Dict[str, object]:
    """What to write for one column: {text: new text} for every cell to change.

    Returns {"converted": {...}, "blanked": [...], "unresolved": [...]} over the
    distinct texts of the column.
    """
    converted: Dict[str, str] = {}
    blanked: List[str] = []
    unresolved: List[str] = []
    readings: Dict[str, Reading] = {}
    distinct = [t for t in dict.fromkeys(values) if t != ""]
    plain = dict(zip(distinct, _plain(pd.Series(distinct, dtype=object))))
    for text in distinct:
        if is_placeholder(text):
            blanked.append(text)
        elif (reading := read_number(text)) is not None:
            readings[text] = reading
        elif not plain[text] and text not in _ABSENT:
            unresolved.append(text)

    # plain cells count too: "12.50" shows what the decimal mark is
    shows = {r.shows for r in readings.values() if r.shows}
    decimal = next(iter(shows)) if len(shows) == 1 else None
    currencies = {r.currency for r in readings.values() if r.currency}
    # A plain "1.234" means over a thousand only if the column writes decimals
    # with "," at least as often as it has such cells.
    comma_cells = sum(1 for t in values if t in readings and readings[t].shows == ",")
    dotted = sum(1 for t in values if t in readings and readings[t].either == "." and plain[t])
    mixed = len(currencies) > 1 and not (
        "yen" in currencies and len(currencies) == 2 and currencies & {"cny", "jpy"})

    for text, reading in readings.items():
        # with both decimal marks in one column, "," is not acted on: the cells
        # that show it stay, so a later call finds the column as unsure as this one
        if len(shows) > 1 and (reading.shows == "," or reading.either == ","):
            unresolved.append(text)
            continue
        if mixed and reading.currency:
            unresolved.append(text)
            continue
        if reading.either and decimal is None:
            # "1,234" may be over a thousand or one and a bit. A plain "1.234"
            # keeps the meaning it has unless the column writes decimals with ",".
            if not plain[text] or "," in shows:
                unresolved.append(text)
                continue
        if reading.either == "." and decimal == "," and plain[text] and dotted > comma_cells:
            unresolved.append(text)
            continue
        # a plain number keeps its digits, unless its "." separates thousands here
        new = (_text(reading, decimal) if not plain[text]
               or (reading.either and decimal == ",") else text.strip())
        if new != text:
            converted[text] = new
    # plain numbers this grammar does not cover (1e5) may still carry spaces
    for text in distinct:
        if plain[text] and text not in readings and text != text.strip():
            converted[text] = text.strip()
    return {"converted": converted, "blanked": blanked, "unresolved": unresolved}


def number_facts(column: pd.Series) -> Dict[str, int]:
    """For a column that holds numbers: cells written as text, and placeholders."""
    if not mostly_numbers(column):
        return {}
    counts = column[column != ""].value_counts()
    plain = _plain(pd.Series(counts.index, index=counts.index, dtype=object))
    formatted = sum(n for t, n in counts.items()
                    if not plain[t] and not is_placeholder(t) and read_number(t) is not None)
    placeholders = sum(n for t, n in counts.items()
                       if is_placeholder(t) and t not in _ABSENT)
    out = {"formatted_number_count": int(formatted), "placeholder_count": int(placeholders)}
    return {k: v for k, v in out.items() if v}
