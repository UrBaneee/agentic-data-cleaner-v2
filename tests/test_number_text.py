"""Amounts written as text become numbers only when they have one reading."""
import pytest

from mcp_server.tools import coerce_types, profiling
from mcp_server.tools._utils import read_csv, read_raw
from mcp_server.tools.number_text import convert_column, mostly_numbers
import pandas as pd


def _column(cells):
    """What the column looks like afterwards, and the cells left unresolved."""
    found = convert_column(cells)
    after = [found["converted"].get(c, "" if c in found["blanked"] else c) for c in cells]
    return after, found["unresolved"]


@pytest.mark.parametrize("text, number", [
    ("$1,234.50", "1234.50"), ("1,234.50 USD", "1234.50"), ("USD 7", "7"),
    ("US$ 3.10", "3.10"), ("€ 5", "5"), ("CHF 1’000", "1000"), ("  $12  ", "12"),
    ("-$3", "-3"), ("$-3", "-3"), ("3-", "-3"), ("(45.00)", "-45.00"), ("($45)", "-45"),
    ("USD (1,200)", "-1200"), ("\u22128", "-8"), ("1,234,567", "1234567"),
    ("1,23,456.00", "123456.00"), ("1 234", "1234"), (" 7 ", "7"), ("1e3 ", "1e3"),
])
def test_one_reading_is_written_exactly(text, number):
    assert _column([text, "2.50"]) == ([number, "2.50"], [])


def test_decimal_commas_are_read_when_the_column_shows_them():
    cells = ["1.234,56", "12,5", "1.234", "€1.000,00", "950"]
    assert _column(cells) == (["1234.56", "12.5", "1234", "1000.00", "950"], [])


@pytest.mark.parametrize("cells, unresolved", [
    (["1,234", "950"], ["1,234"]),                       # thousands or decimals?
    (["1,234", "12,5", "12.50"], ["1,234", "12,5"]),     # the column does both
    (["$5", "€6", "7"], ["$5", "€6"]),                   # two currencies
    (["$5", "CAD 6"], ["$5", "CAD 6"]),                  # which dollar?
    (["50%", "3 units", "1k", "$ -", "12 - 14", "2024-01-05"],
     ["50%", "3 units", "1k", "$ -", "12 - 14", "2024-01-05"]),
    (["-(5)", "-5-"], ["-(5)", "-5-"]),
])
def test_two_readings_are_left_as_written(cells, unresolved):
    after, left = _column(cells)
    assert left == unresolved
    assert [a for a, c in zip(after, cells) if c in unresolved] == unresolved


def test_one_comma_does_not_turn_many_three_decimal_values_into_thousands():
    cells = ["1.125", "2.250", "3.375", "1,5"]
    after, left = _column(cells)
    assert after == ["1.125", "2.250", "3.375", "1.5"]
    assert left == ["1.125", "2.250", "3.375"]


def test_placeholders_are_blanked_and_codes_are_not_numbers():
    assert _column(["N/A", "-", "TBD", "Unknown", "4"]) == (["", "", "", "", "4"], [])
    assert not mostly_numbers(pd.Series(["007", "012", "$5"]))
    assert not mostly_numbers(pd.Series(["north", "south", "-", "5"]))


DIRTY = ["$1,200.00", "(45.00)", "N/A", "-", "12.50", "980", "1.5e2", "50%"] * 3


def _file(tmp_path, cells):
    path = tmp_path / "v0.csv"
    pd.DataFrame({"note": ["a $5 fee"] * len(cells), "amount": cells}).to_csv(path, index=False)
    return str(path)


def test_coerce_types_writes_counts_and_is_stable(tmp_path):
    path = _file(tmp_path, DIRTY)
    out = coerce_types.run(path, {"numeric_columns": ["amount"], "text_numbers": True},
                           str(tmp_path / "a"))
    after = read_raw(out["output_dataset_path"])
    assert after["amount"].tolist() == ["1200.00", "-45.00", "", "", "12.50", "980", "1.5e2", "50%"] * 3
    assert after["note"].tolist() == ["a $5 fee"] * len(DIRTY)
    counts = out["change_summary"]["columns_coerced"][0]
    assert (counts["converted_count"], counts["blanked_count"], counts["unresolved_count"]) == (6, 6, 3)
    again = coerce_types.run(out["output_dataset_path"],
                             {"numeric_columns": ["amount"], "text_numbers": True},
                             str(tmp_path / "b"))
    assert read_raw(again["output_dataset_path"]).equals(after)


def test_without_the_executor_flag_nothing_is_rewritten(tmp_path):
    path = _file(tmp_path, DIRTY)
    out = coerce_types.run(path, {"numeric_columns": ["amount"]}, str(tmp_path / "a"))
    assert read_raw(out["output_dataset_path"]).equals(read_raw(path))


def test_the_profile_recognises_the_column(tmp_path):
    df = read_csv(_file(tmp_path, DIRTY))
    report = profiling.run(_file(tmp_path, DIRTY), {}, str(tmp_path / "p"))
    assert df["amount"].dtype == object
    columns = {c["name"]: c for c in (report.get("report") or report).get("columns", [])}
    if not columns:  # the report is on disk
        import json
        columns = {c["name"]: c for c in json.load(open(report["report_path"]))["columns"]}
    assert columns["amount"]["looks_numeric"]
    assert columns["amount"]["formatted_number_count"] == 6
    assert columns["amount"]["placeholder_count"] == 3  # "N/A" is already missing
    assert not columns["note"]["looks_numeric"]


def test_a_column_the_request_may_not_write_keeps_its_text(tmp_path):
    from agent.enforcement import Enforcer
    path = tmp_path / "v0.csv"
    path.write_text("price,cost\n$5,$6\n")
    enforcer = Enforcer({"permissions": {"write_columns": ["price"], "row_removal": [],
                                         "schema_change": False},
                         "unit_price_rules": []}, str(path), str(tmp_path))
    params = enforcer.narrow("s", "coerce_types", {"numeric_columns": ["price", "cost"]}, str(path))
    out = coerce_types.run(str(path), params, str(tmp_path / "run"))
    assert read_raw(out["output_dataset_path"]).values.tolist() == [["5", "$6"]]
