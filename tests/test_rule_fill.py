"""Numeric blanks under constraints: no statistics, only the unit-price rule (K6, K9, K11)."""
import asyncio
import json

import pandas as pd
import pytest

from agent.enforcement import Enforcer, PermissionViolation, _decimals
from mcp_server.mcp_app import clean_dataset
from mcp_server.tools._utils import read_raw
from test_constraints import _clean, _intent, _rule, _statuses, _step

# unit price of "a" is 2.50; row 4 is blank, row 5 has no quantity, "b" is too small
SALES = ("product,revenue,units,note\n"
         "a,2.50,1,x\n"
         "a,5.00,2,y\n"
         "a,7.50,3,x\n"
         "a,10.00,4,x\n"
         "a,,3,x\n"
         "a,,,y\n"
         "b,,2,\n"
         "a,2.50,1,x\n")


@pytest.fixture
def sales(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text(SALES)
    return str(path)


def _sales_intent(rules=None, **over):
    return _intent(rules=[_rule(group_by=["product"])] if rules is None else rules,
                   relevant=["revenue", "note"], **{"write": ("revenue", "note"), **over})


def _rule_result(result):
    rule = result["constraint_enforcement"]["rule_results"][0]
    return rule, json.loads(open(rule["flags_path"]).read())


def _reasons(flags):
    return {entry["row"]: entry["reason"] for entry in flags["unfilled"]}


def test_blank_amounts_are_filled_only_from_the_rule(tmp_path, sales):
    result = _clean(tmp_path, sales, _sales_intent(),
                    [_step(1, "handle_missing", {"strategy": {"numeric": "median"}})])
    after = read_raw(result["cleaned_path"])
    assert after["revenue"].tolist() == [
        "2.50", "5.00", "7.50", "10.00", "7.50", "", "", "2.50"]
    assert after["units"].iloc[5] == ""                      # numeric, never filled
    assert after["note"].iloc[6] == "x"                      # text is filled as before
    blocked = result["constraint_enforcement"]["blocked"]
    assert [(b["effect"], b["reason"], b["columns"]) for b in blocked
            if b["reason"] == "numeric_fill_not_allowed"] == [
        ("columns_excluded", "numeric_fill_not_allowed", ["revenue"])]
    rule, flags = _rule_result(result)
    assert (rule["rows_filled"], rule["rows_blank"], rule["rows_repaired"]) == (1, 2, 0)
    assert flags["fills"] == [{"row": 4, "filled_value": 7.5, "reference_unit_price": 2.5}]
    assert _reasons(flags) == {5: "no_quantity", 6: "group_unavailable"}


@pytest.mark.parametrize("over,steps,reason", [
    (dict(write=("note",)), [_step(1, "handle_missing")], "column_not_writable"),
    (dict(rules=[_rule(group_by=["product"], min_group_rows=100)]),
     [_step(1, "handle_missing")], "rule_unverifiable"),
    (dict(rules=[_rule(group_by=["product"]), _rule(rule_id="two", group_by=[])]),
     [_step(1, "handle_missing")], "ambiguous_rule"),
    ({}, [], "step_not_run"),
    ({}, [_step(1, "handle_missing", confidence=0.1)], "step_not_run"),
    ({}, [_step(1, "handle_missing", {"skip_columns": ["revenue"]})], "step_not_run"),
    ({}, [_step(1, "handle_missing", {"null_threshold": 0.1})], "step_not_run"),
])
def test_why_an_amount_stays_blank(tmp_path, sales, over, steps, reason):
    steps = steps or [_step(1, "validate_data")]
    result = _clean(tmp_path, sales, _sales_intent(**over), steps)
    assert read_raw(result["cleaned_path"])["revenue"].tolist()[4:7] == ["", "", ""]
    rule, flags = _rule_result(result)
    assert (rule["rows_filled"], rule["rows_blank"]) == (0, 3)
    assert _reasons(flags)[4] == reason


@pytest.mark.parametrize("quantity", ["0", "-3", "n/a"])
def test_a_row_without_a_positive_quantity_is_not_filled(tmp_path, quantity):
    path = tmp_path / "in.csv"
    path.write_text(SALES.replace("a,,3,x", f"a,,{quantity},x"))
    result = _clean(tmp_path, str(path), _sales_intent(), [_step(1, "handle_missing")])
    _, flags = _rule_result(result)
    assert _reasons(flags)[4] == "no_quantity"


def test_a_group_with_a_negative_amount_is_not_filled(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text(SALES.replace("a,5.00,2,y", "a,-5.00,2,y"))
    result = _clean(tmp_path, str(path), _sales_intent(), [_step(1, "handle_missing")])
    _, flags = _rule_result(result)
    assert _reasons(flags)[4] == "negative_in_group"


def test_nothing_to_do_skips_the_step_without_holding_back_the_next(tmp_path, sales):
    result = _clean(tmp_path, sales, _sales_intent(write=("revenue",), rules=[]), [
        _step(1, "handle_missing"), _step(2, "deduplicate", depends_on=["s1"])])
    assert [s[1:] for s in _statuses(result)] == [("skipped", "other"), ("executed", None)]
    assert result["needs_review"] is False
    assert result["constraint_enforcement"]["blocked"][-1]["reason"] == "numeric_fill_not_allowed"


@pytest.mark.parametrize("removal", [["exact_duplicate"], ["exact_duplicate", "other"]])
def test_a_filled_value_does_not_make_two_rows_duplicates(tmp_path, removal):
    path = tmp_path / "in.csv"
    path.write_text(SALES.replace("a,7.50,3,x", "a,7.50,3,x\na,,3,x"))
    result = _clean(tmp_path, str(path), _sales_intent(removal=removal), [
        _step(1, "handle_missing"), _step(2, "deduplicate", depends_on=["s1"])])
    after = read_raw(result["cleaned_path"])
    # one blank copy and the repeated first row go; the real 7.50 stays beside the filled one
    assert after.iloc[:, :3].values.tolist().count(["a", "7.50", "3"]) == 2
    assert len(after) == 7
    rule, flags = _rule_result(result)
    assert rule["rows_filled"] == 1 and [f["row"] for f in flags["fills"]] == [3, 5]


def test_the_final_check_rejects_a_numeric_blank_filled_elsewise(tmp_path, sales):
    block = _sales_intent()["constraints"]
    enforcer = Enforcer(block, sales, str(tmp_path))
    bad = tmp_path / "bad.csv"
    bad.write_text(SALES.replace("a,,3,x", "a,9.99,3,x"))
    with pytest.raises(PermissionViolation):
        enforcer.verify_output(str(bad))


def test_without_constraints_numeric_blanks_are_filled_as_before(tmp_path, sales):
    plan = {"plan_id": "n", "intent": {"dataset_path": sales, "detected_issues": []},
            "steps": [_step(1, "handle_missing")]}
    result = asyncio.run(clean_dataset(sales, plan=json.dumps(plan), run_id="n",
                                       artifact_root=str(tmp_path)))
    assert "" not in read_raw(result["cleaned_path"])["revenue"].tolist()


@pytest.mark.parametrize("texts,places", [
    (["2.50", "5.00", "7.5"], 2),                      # trailing zeros count
    (["1.25", "2.50", "2468.3999999999996"], 2),       # float noise is outvoted
    (["1.5", "2.25"], 2),                              # tie: the larger
    (["3", "4", "1.25"], 0),
    (["2.50"] * 1 + ["1.5"] * 3, 1),                   # counted by row
    (["1.5e3", "25e-3", "1e-3"], 3),
    (["", "NA", "inf", "abc"], 0),
])
def test_the_fill_uses_the_most_common_decimal_places(texts, places):
    assert _decimals(pd.Series(texts)) == places
