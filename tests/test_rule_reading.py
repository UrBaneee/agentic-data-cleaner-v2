"""What the unit-price rule reads, and what a call reports about it (K8, K11)."""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent.enforcement import Enforcer, PermissionViolation
from agent.rule_reading import amounts, declared_values, labels, open_cells, rewritten
from mcp_server.tools import (clean_strings, coerce_types, deduplicate, handle_missing,
                              normalize_dates, repair_magnitude)
from mcp_server.tools._utils import read_raw

PRICE = {"desk lamp": 20.0, "desk": 150.0, "office chair": 45.0, "shelf": 80.0}
RULE = {"rule_id": "p", "amount_column": "revenue", "quantity_column": "units",
        "group_by": ["product"], "reference": "group_median", "relative_tolerance": .25,
        "min_group_rows": 30, "min_consistent_share": .9}
COLUMNS = ["order", "date", "product", "revenue", "units"]


def test_labels_fold_case_and_spaces_only():
    cells = pd.Series(["Desk  Lamp", " desk lamp", "DESK LAMP ", "desk lamps", "D. Lamp", "  "])
    assert labels(cells).tolist() == ["desk lamp"] * 3 + ["desk lamps", "d. lamp", ""]


def test_spellings_declared_as_different_values_stay_apart():
    cells = pd.Series(["pH", "Ph", "PH", "North", "north"])
    assert labels(cells, {"pH", "Ph", "north"}).tolist() == ["pH", "Ph", "PH", "north", "north"]


def test_an_amount_with_two_readings_is_no_number_and_a_placeholder_is_blank():
    cells = pd.Series(["$5.00", "N/A", "-", "1.125", "1,5", "2.250", "7"])
    # both decimal marks in one column: neither "," nor a three-digit "." is read
    assert amounts(cells).tolist() == ["5.00", "", "", "?", "?", "?", "7"]
    assert amounts(pd.Series(["1,5", "1.234", "8"])).tolist() == ["1.5", "1234", "8"]


def clean(n=3000, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        product = list(PRICE)[rng.integers(4)]
        units = int(rng.integers(2, 20))
        amount = PRICE[product] * units * rng.uniform(.95, 1.05)
        if product == "shelf" and rng.random() < .04:  # a refund
            amount = -amount
        day = date(2023, 1, 1) + timedelta(days=i * 365 // n)
        rows.append([f"o{i}", day.isoformat(), product.title(), f"{amount:.2f}", str(units)])
    return pd.DataFrame(rows, columns=COLUMNS)


def dirtied(table, seed=9):
    """Every kind of dirt at once; returns the table and what each row got."""
    rng = np.random.default_rng(seed)
    out = table.copy()
    kind = {}

    def take(share, rows=None):
        rows = range(len(out)) if rows is None else rows
        free = np.array([i for i in rows if i not in kind])
        return rng.choice(free, int(len(out) * share), replace=False)

    def each(name, share, column, change, rows=None):
        for i in take(share, rows):
            out.at[i, column] = change(out.at[i, column])
            kind[int(i)] = name

    sales = [i for i, v in enumerate(table["revenue"]) if not v.startswith("-")]
    for i, value in enumerate(table["revenue"]):  # refunds in accounting form
        if value.startswith("-"):
            out.at[i, "revenue"] = f"({value[1:]})"
            kind[i] = "bracketed"
    money = lambda t: f"${float(t):,.2f}"
    swapped = lambda t: f"{float(t):,.2f}".translate(str.maketrans(",.", ".,"))
    each("x10", .01, "revenue", lambda t: f"{float(t) * 10:.2f}", sales)
    each("x10 as text", .01, "revenue", lambda t: money(float(t) * 10), sales)
    each("symbol", .03, "revenue", money, sales)
    each("code", .02, "revenue", lambda t: f"{float(t):.2f} USD", sales)
    each("spaces", .02, "revenue", lambda t: f"  {t} ", sales)
    each("decimal comma", .005, "revenue", swapped, sales)
    each("placeholder", .02, "revenue", lambda t: ["N/A", "-", "TBD"][len(t) % 3], sales)
    each("empty", .02, "revenue", lambda t: "", sales)
    each("percent", .005, "revenue", lambda t: "50%", sales)
    each("units word", .01, "units", lambda t: f"{t} units")
    each("units spaces", .01, "units", lambda t: f" {t} ")
    each("units placeholder", .01, "units", lambda t: "unknown")
    each("case", .05, "product", str.upper)
    each("label spaces", .05, "product", lambda t: "  " + t.replace(" ", "   ") + " ")
    each("date form", .05, "date", lambda t: f"{t[5:7]}/{t[8:]}/{t[:4]}")
    targets = take(.01)
    for i in targets:
        kind[int(i)] = "copy"
    for i, source in zip(targets, take(.01)):  # exact copies of untouched rows
        out.iloc[i] = out.iloc[source]
        kind[int(source)] = "copied"
    return out, kind


def clean_call(tmp_path, table, glossary=None,
               write=("date", "product", "revenue", "units")):
    path = tmp_path / "v0.csv"
    table.to_csv(path, index=False)
    enforcer = Enforcer({"permissions": {"write_columns": list(write),
                                         "row_removal": ["exact_duplicate"],
                                         "schema_change": False},
                         "unit_price_rules": [RULE]},
                        str(path), str(tmp_path / "constraints"), {}, glossary)
    current = str(path)
    for i, (tool, run, params) in enumerate([
            ("clean_strings", clean_strings.run,
             {"columns": ["product", "revenue", "units"], "case_columns": ["product"]}),
            ("coerce_types", coerce_types.run, {"numeric_columns": ["revenue", "units"]}),
            ("handle_missing", handle_missing.run, {"strategy": {"categorical": "mode"}}),
            ("normalize_dates", normalize_dates.run, {"date_columns": ["date"]}),
            ("repair_magnitude", repair_magnitude.run, {}),
            ("deduplicate", deduplicate.run, {})]):
        narrowed = enforcer.narrow(f"s{i}", tool, params, current)
        if narrowed is None:
            continue
        after = run(current, narrowed, str(tmp_path / f"run{i}"))["output_dataset_path"]
        enforcer.observe(tool, current, after)
        current = after
    enforcer.verify_output(current)
    return read_raw(current), enforcer.report()


@pytest.mark.parametrize("rows", [3000, 50000])
def test_all_kinds_of_dirt_together(tmp_path, rows):
    truth = clean(rows)
    dirty, kind = dirtied(truth)
    out, report = clean_call(tmp_path, dirty)
    result = report["rule_results"][0]
    flags = json.loads(Path(result["flags_path"]).read_text())
    kept = [int(o[1:]) for o in out["order"]]
    count = lambda name: sum(k == name for k in kind.values())
    assert len(out) == rows - count("copy")
    assert out["date"].tolist() == truth["date"].iloc[kept].tolist()

    wrong, restored = [], {}
    filled = {f["row"] for f in flags["fills"]}
    for position, i in enumerate(kept):
        got, was = out.at[position, "revenue"], truth.at[i, "revenue"]
        units, name = out.at[position, "units"], kind.get(i, "clean")
        if name == "units word":
            assert units == f"{truth.at[i, 'units']} units"
        elif name == "units placeholder":
            assert units == ""
        else:
            assert units == truth.at[i, "units"]
        if i in filled:          # an estimate, within the spread of prices
            assert abs(float(got) / float(was) - 1) < .11
        elif name == "percent":
            assert got == "50%"
        elif name == "decimal comma":  # the column shows both marks
            assert got == dirty.at[i, "revenue"]
        elif got == "" or float(got) == float(was):
            restored[name] = restored.get(name, 0) + (got != "")
        elif name.startswith("x10"):
            assert float(got) == pytest.approx(float(was) * 10)  # flagged, not guessed
        else:
            wrong.append((name, was, got))
    assert not wrong
    for name in ("symbol", "code", "spaces", "bracketed"):
        assert restored.get(name, 0) == count(name)
    for name in ("x10", "x10 as text"):
        assert restored.get(name, 0) > .7 * count(name)
    # a group with a refund is repaired but never filled: the sign is unknown
    blanks = [i for i in kept if kind.get(i) in ("placeholder", "empty")]
    shelf = sum(truth.at[i, "product"] == "Shelf" for i in blanks)
    assert not any(truth.at[i, "product"] == "Shelf" for i in filled)
    assert result["rows_filled"] >= .97 * (len(blanks) - shelf)
    revenue, units = sorted(report["number_conversion"], key=lambda c: c["column"])
    assert revenue["blanked"] == count("placeholder")
    assert revenue["unresolved"] == count("percent") + count("decimal comma")
    assert (units["blanked"], units["unresolved"]) == (count("units placeholder"),
                                                        count("units word"))


def test_folding_labels_changes_no_label_text(tmp_path):
    truth = clean()
    dirty, _ = dirtied(truth)
    out, _ = clean_call(tmp_path, dirty, write=("revenue",))
    assert out["product"].tolist() == [dirty.at[int(o[1:]), "product"] for o in out["order"]]


def test_declared_spellings_are_checked_as_separate_groups(tmp_path):
    small = clean(100)
    small.loc[::2, "product"] = small.loc[::2, "product"].str.upper()
    values = [{"value": v} for p in PRICE for v in (p.title(), p.upper())]
    checked = []
    for name, glossary in (("folded", None),
                           ("apart", [{"column": "product", "value_semantics": values}])):
        (tmp_path / name).mkdir()
        report = clean_call(tmp_path / name, small, glossary)[1]
        checked.append(report["rule_results"][0]["rows_checked"])
    assert checked[1] < checked[0]  # half-sized groups fall under min_group_rows


def _enforcer(tmp_path, text, write, glossary=None):
    path = tmp_path / "v0.csv"
    path.write_text(text)
    constraints = {"permissions": {"write_columns": write, "row_removal": [],
                                   "schema_change": False}, "unit_price_rules": []}
    return str(path), Enforcer(constraints, str(path), str(tmp_path / "c"), {}, glossary)


def test_unresolved_and_unconverted_are_counted_apart(tmp_path):
    cells = ["$5.00", "TBD", "N/A", "50%", "1.00", "2.00"]
    _, enforcer = _enforcer(tmp_path, "cost\n" + "\n".join(cells) + "\n", ["cost"])
    assert enforcer.number_conversion() == [
        {"column": "cost", "converted": 0, "blanked": 0, "unresolved": 1, "unconverted": 3}]


def test_counts_of_cells_that_only_lost_spaces_or_read_as_nothing():
    before, after = pd.Series([" $5 ", " TBD "]), pd.Series(["$5", "TBD"])
    assert rewritten(before, after) == (0, 0)
    assert open_cells(after) == (0, 2)
    assert open_cells(pd.Series(["<NA>", "#NA", "  ", "NaN", "", "5"])) == (3, 1)


@pytest.mark.parametrize("listed", [3, "pH", {"value": "pH"}, [{"value": "pH"}, 3], None])
def test_value_semantics_that_is_no_list_of_objects_declares_nothing(tmp_path, listed):
    glossary = [{"column": "cost", "value_semantics": listed}]
    assert declared_values(glossary) == {}
    _enforcer(tmp_path, "cost\n5\n", ["cost"], glossary)


def test_a_placeholder_filled_in_a_column_without_a_rule_is_refused(tmp_path):
    path, enforcer = _enforcer(tmp_path, "cost\n5\n6\n7\nTBD\n", ["cost"])
    output = tmp_path / "out.csv"
    output.write_text("cost\n5\n6\n7\n6\n")
    with pytest.raises(PermissionViolation):
        enforcer.verify_output(str(output))
