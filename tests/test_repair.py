"""Magnitude repair, constraint contract "2" K9 (2).

Three made-up table structures, none derived from any acceptance data, and the
cases of handoff appendix HH.5. The property that matters everywhere: a changed
amount equals the amount before the damage; flagging is always acceptable.
"""
import asyncio
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from agent.contracts.plan import validate_plan
from agent.enforcement import Enforcer
from agent.repair import MARGIN, slack
from mcp_server.mcp_app import clean_dataset
from mcp_server.tools._utils import read_raw
from test_constraints import _clean, _step

DAY0 = date(2022, 1, 1)


def _money(value):
    return f"{value:.2f}"


def shop(rows=4000, seed=1):
    """Integer quantities in a narrow range per group, several dimensions."""
    rng = np.random.default_rng(seed)
    price = {"pa": 12.0, "pb": 30.0, "pc": 55.0, "pd": 140.0}
    out = []
    for i in range(rows):
        product = list(price)[rng.integers(4)]
        units = int(rng.integers(4, 21))
        out.append({"day": str(DAY0 + timedelta(days=i * 700 // rows)),
                    "region": f"r{rng.integers(4)}", "channel": f"c{rng.integers(2)}",
                    "product": product, "units": str(units),
                    "revenue": _money(units * price[product] * rng.uniform(.93, 1.07))})
    return pd.DataFrame(out)


SHOP = dict(amount="revenue", quantity="units", group_by=["product"],
            roles={"day": "time", "region": "dimension", "channel": "dimension",
                   "product": "dimension", "units": "metric", "revenue": "metric"})


def workshop(rows=1500, seed=2):
    """One-decimal quantities spread over two orders of magnitude, two group keys."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(rows):
        garage, vehicle = f"g{rng.integers(3)}", f"v{rng.integers(2)}"
        rate = 40 + 10 * int(garage[1]) + 25 * int(vehicle[1])
        hours = float(np.exp(rng.uniform(np.log(.5), np.log(40))))
        out.append({"ticket": f"t{i}", "day": str(DAY0 + timedelta(days=i // 4)),
                    "garage": garage, "vehicle": vehicle, "hours": f"{hours:.1f}",
                    "fee": _money(round(hours, 1) * rate * rng.uniform(.95, 1.05))})
    return pd.DataFrame(out)


WORKSHOP = dict(amount="fee", quantity="hours", group_by=["garage", "vehicle"],
                roles={"ticket": "dimension", "day": "time", "garage": "dimension",
                       "vehicle": "dimension", "hours": "metric", "fee": "metric"})


def stall(seed=3):
    """A small table: one group of 60, one too small, one with refunds."""
    rng = np.random.default_rng(seed)
    out = []
    for group, rows in (("main", 60), ("tiny", 5), ("refunds", 20)):
        for i in range(rows):
            qty = int(rng.integers(5, 13))
            sign = -1 if group == "refunds" and i % 7 == 0 else 1
            out.append({"day": str(DAY0 + timedelta(days=i)), "stand": group, "qty": str(qty),
                        "total": _money(sign * qty * 4.0 * rng.uniform(.96, 1.04))})
    return pd.DataFrame(out)


STALL = dict(amount="total", quantity="qty", group_by=["stand"],
             roles={"day": "time", "stand": "dimension", "qty": "metric", "total": "metric"})


def _rule(shape, **over):
    return {"rule_id": "price", "amount_column": shape["amount"],
            "quantity_column": shape["quantity"], "group_by": shape["group_by"],
            "reference": "group_median", "relative_tolerance": .25,
            "min_group_rows": 8, "min_consistent_share": .6, **over}


def _repairs(tmp_path, frame, shape, **over):
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    block = {"permissions": {"write_columns": [shape["amount"]],
                             "row_removal": ["exact_duplicate"], "schema_change": False},
             "unit_price_rules": [_rule(shape, **over)]}
    enforcer = Enforcer(block, str(path), str(tmp_path / "out"), shape["roles"])
    check = enforcer._check(block["unit_price_rules"][0])
    return check["repairs"], {int(i) for i in check["flagged"]}


def _scale(frame, rows, column, factor, money=True):
    for row in rows:
        value = float(frame.at[row, column]) * factor
        frame.at[row, column] = _money(value) if money else str(max(1, int(round(value))))


def _pick(frame, share, seed):
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(len(frame), int(len(frame) * share), replace=False))


def _wrong(found, clean, column):
    return [r for r, text in found.items() if abs(float(text) - float(clean.at[r, column])) > .06]


@pytest.mark.parametrize("make,shape,floor", [
    (shop, SHOP, .9),
    (workshop, WORKSHOP, .1),  # wide quantities: most rows can only be flagged
])
@pytest.mark.parametrize("factor", [10, 100, .1])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_scattered_scaling_is_repaired_only_to_the_original(
        tmp_path, make, shape, floor, factor, seed):
    clean = make(seed=seed)
    dirty, hit = clean.copy(), _pick(clean, .012, seed + 1)
    _scale(dirty, hit, shape["amount"], factor)
    found, _ = _repairs(tmp_path, dirty, shape)
    assert _wrong(found, clean, shape["amount"]) == []
    assert set(found) <= set(hit)
    if factor > 1:
        assert len(found) >= floor * len(hit)


@pytest.mark.parametrize("make,shape", [(shop, SHOP), (workshop, WORKSHOP)])
@pytest.mark.parametrize("factor", [.1, 10, .01])
@pytest.mark.parametrize("seed", [21, 22, 23])
def test_a_wrong_quantity_beside_a_right_amount_is_never_acted_on(
        tmp_path, make, shape, factor, seed):
    clean = make(seed=seed)
    dirty, hit = clean.copy(), _pick(clean, .03, seed)
    for row in hit:
        value = float(dirty.at[row, shape["quantity"]]) * factor
        dirty.at[row, shape["quantity"]] = (
            str(max(1, int(round(value)))) if shape is SHOP else f"{max(.1, value):.1f}")
    found, _ = _repairs(tmp_path, dirty, shape)
    assert found == {}


def test_both_columns_scaled_is_not_a_candidate(tmp_path):
    frame = shop()
    for row in _pick(frame, .02, 5):
        _scale(frame, [row], "revenue", 10)
        frame.at[row, "units"] = str(int(frame.at[row, "units"]) * 10)
    found, flagged = _repairs(tmp_path, frame, SHOP)
    assert found == {} and flagged == set()


def _window(frame, share=(.4, .5), **where):
    low, high = (int(len(frame) * s) for s in share)
    mask = (frame.index >= low) & (frame.index < high)
    for column, value in where.items():
        mask &= frame[column] == value
    return [int(i) for i in frame.index[mask]]


@pytest.mark.parametrize("factor", [.7, 1.2, 1.3])  # HH.5 cases 1 and 2
def test_a_units_event_changes_nothing(tmp_path, factor):
    frame = shop()
    rows = _window(frame, region="r1")
    _scale(frame, rows, "units", factor, money=False)
    found, flagged = _repairs(tmp_path, frame, SHOP)
    assert found == {}
    if factor < 1:
        assert flagged & set(rows)


@pytest.mark.parametrize("column,factor", [  # HH.5 cases 3 and 5
    ("units", .7), ("units", 1.3), ("revenue", .3), ("revenue", .7),
    ("revenue", .1), ("revenue", 10)])
def test_scaling_inside_an_event_window_is_restored_or_only_flagged(tmp_path, column, factor):
    frame = shop()
    event = _window(frame, region="r1")
    _scale(frame, event, column, factor, money=column == "revenue")
    before = frame.copy()                    # the event, without the injected errors
    hit = _pick(frame, .02, 7) + event[:3]
    _scale(frame, sorted(set(hit)), "revenue", 10)
    found, _ = _repairs(tmp_path, frame, SHOP)
    assert _wrong(found, before, "revenue") == []
    assert set(found) <= set(hit)
    assert found                             # errors outside the window still go


def test_units_cut_to_a_tenth_looks_like_a_scaled_amount_and_is_left(tmp_path):
    """HH.5 case 4, as a window and as scattered rows, rounding included."""
    for rows in (_window(shop(), region="r2"), _pick(shop(), .02, 9)):
        frame = shop()
        _scale(frame, rows, "units", .1, money=False)
        found, flagged = _repairs(tmp_path, frame, SHOP)
        assert found == {} and flagged


def test_a_swept_change_is_left_even_where_each_row_alone_would_qualify(tmp_path):
    frame = shop()
    rows = _window(frame, (.6, .65), product="pb")
    _scale(frame, rows, "revenue", 10)
    assert _repairs(tmp_path, frame, SHOP)[0] == {}
    alone = shop()
    _scale(alone, rows[:1], "revenue", 10)
    assert set(_repairs(tmp_path, alone, SHOP)[0]) == set(rows[:1])


def test_small_groups_and_refund_rows_are_left(tmp_path):
    clean = stall()
    dirty = clean.copy()
    main, tiny, sale, refund = 3, 62, 70, 65  # the last two share the refunds group
    assert clean.at[refund, "total"].startswith("-")
    _scale(dirty, [main, tiny, sale, refund], "total", 10)
    found, _ = _repairs(tmp_path, dirty, STALL)
    assert found == {main: clean.at[main, "total"], sale: clean.at[sale, "total"]}


def test_a_factor_that_is_no_power_of_ten_is_only_flagged(tmp_path):
    frame = stall()
    _scale(frame, [1], "total", 5)
    _scale(frame, [2], "total", 33)
    found, flagged = _repairs(tmp_path, frame, STALL)
    assert found == {} and {1, 2} <= flagged


def test_a_small_amount_that_could_be_a_quantity_error_is_left(tmp_path):
    frame = stall()
    frame.at[0, "qty"] = "1"                  # 1 x 10 is a quantity this group has
    frame.at[0, "total"] = _money(1 * 4.0 * 10)
    assert _repairs(tmp_path, frame, STALL)[0] == {}


def test_two_rules_for_one_amount_change_nothing(tmp_path):
    frame = shop()
    _scale(frame, [5], "revenue", 10)
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    rules = [_rule(SHOP), _rule(SHOP, rule_id="other")]
    block = {"permissions": {"write_columns": ["revenue"], "row_removal": [],
                             "schema_change": False}, "unit_price_rules": rules}
    enforcer = Enforcer(block, str(path), str(tmp_path / "out"), SHOP["roles"])
    assert all(enforcer._check(rule)["repairs"] == {} for rule in rules)


# ------------------------------------------------------------ the whole call

def _intent(shape, frame, write=None, removal=("exact_duplicate",), **rule):
    columns = list(frame.columns)
    return {
        "intent_contract_version": "1",
        "analysis": {"resolution_status": "full", "resolved_columns": [
            {"name": c, "role": shape["roles"][c]} for c in columns]},
        "column_scope": {"columns": columns, "mutation": "advisory"},
        "constraints": {
            "constraint_contract_version": "2",
            "permissions": {"write_columns": [shape["amount"]] if write is None else write,
                            "row_removal": list(removal), "schema_change": False},
            "unit_price_rules": [_rule(shape, **rule)],
        },
    }


@pytest.fixture
def table(tmp_path):
    """A shop table with a scaled amount, its untouched twin, and an exact copy."""
    frame = shop(rows=400)
    frame = pd.concat([frame, frame.iloc[[10, 20]]], ignore_index=True)  # 400, 401
    _scale(frame, [10, 30], "revenue", 10)          # row 400 keeps the right amount
    path = tmp_path / "in.csv"
    frame.to_csv(path, index=False)
    return str(path), frame


def _run(tmp_path, path, intent, run_id="r"):
    result = asyncio.run(clean_dataset(path, run_id=run_id, artifact_root=str(tmp_path),
                                       intent=intent, planner_mode="rule"))
    assert not result.get("error"), result
    rule = result["constraint_enforcement"]["rule_results"][0]
    flags = json.loads(open(rule["flags_path"]).read())["flags"]
    return result, rule, {f["row"]: f for f in flags}


def test_the_rule_planner_repairs_and_the_repair_does_not_make_a_duplicate(tmp_path, table):
    path, frame = table
    result, rule, flags = _run(tmp_path, path, _intent(SHOP, frame))
    tools = [s["mcp_tool"] for s in result["execution_plan"]["steps"]]
    assert "repair_magnitude" in tools
    if "deduplicate" in tools:
        assert tools.index("repair_magnitude") < tools.index("deduplicate")
    out = read_raw(result["cleaned_path"])
    assert (rule["rows_flagged"], rule["rows_repaired"]) == (2, 2)
    assert flags[30]["repaired"] is True and flags[30]["not_repaired_reason"] is None
    assert flags[30]["repaired_value"] == pytest.approx(float(frame.at[30, "revenue"]) / 10)
    # row 401 was an exact copy and goes; row 400 equals row 10 only after repair
    assert len(out) == 401
    assert out.iloc[10].tolist() == out.iloc[400].tolist()


def test_when_other_rows_may_go_the_repaired_twin_goes_too(tmp_path, table):
    path, frame = table
    intent = _intent(SHOP, frame, removal=("exact_duplicate", "other"))
    plan_steps = [_step(1, "repair_magnitude"), _step(2, "deduplicate")]
    result = _clean(tmp_path, path, intent, plan_steps)
    assert len(read_raw(result["cleaned_path"])) == 400


@pytest.mark.parametrize("write,steps,rule,reason", [  # HH.5 case 7
    ([], [_step(1, "repair_magnitude")], {}, "column_not_writable"),
    (["revenue"], [_step(1, "clean_strings")], {}, "repair_step_not_run"),
    (["revenue"], [_step(1, "repair_magnitude", confidence=0.1)], {}, "repair_step_not_run"),
    (["revenue"], [_step(1, "repair_magnitude", {"skip_columns": ["revenue"]})], {},
     "repair_step_not_run"),
    (["revenue"], [_step(1, "repair_magnitude")],
     {"relative_tolerance": .001, "min_consistent_share": 1.0}, "rule_unverifiable"),
])
def test_why_nothing_was_repaired(tmp_path, table, write, steps, rule, reason):
    path, frame = table
    result = _clean(tmp_path, path, _intent(SHOP, frame, write=write, **rule), steps)
    assert not result.get("error"), result
    echo = result["constraint_enforcement"]
    assert echo["rule_results"][0]["rows_repaired"] == 0
    flags = json.loads(open(echo["rule_results"][0]["flags_path"]).read())["flags"]
    assert {f["not_repaired_reason"] for f in flags} == {reason}
    assert read_raw(result["cleaned_path"])["revenue"].tolist() == read_raw(path)["revenue"].tolist()


@pytest.mark.parametrize("tools", [
    ["repair_magnitude", "handle_missing"],
    ["repair_magnitude", "normalize_dates"],
    ["deduplicate", "repair_magnitude"],
    ["remove_duplicates", "repair_magnitude"],
])
def test_a_plan_in_the_wrong_order_is_invalid(tools):
    plan = {"intent": {"dataset_path": "a", "detected_issues": []},
            "steps": [_step(i, tool) for i, tool in enumerate(tools)]}
    with pytest.raises(ValueError, match="repair_magnitude must come after"):
        validate_plan(plan)


def test_a_change_to_one_product_in_one_region_is_left(tmp_path):
    frame = shop()
    rows = _window(frame, (.6, .68), product="pb", region="r1")
    _scale(frame, rows, "revenue", 10)
    assert _repairs(tmp_path, frame, SHOP)[0] == {}


@pytest.mark.parametrize("where", [dict(region="r1"), dict(product="pb", region="r1")])
def test_protection_does_not_need_the_roles_to_be_listed(tmp_path, where):
    frame = shop()
    _scale(frame, _window(frame, (.6, .68), **where), "revenue", 10)
    unlisted = dict(SHOP, roles={"units": "metric", "revenue": "metric"})
    assert _repairs(tmp_path, frame, unlisted)[0] == {}


def test_day_first_dates_keep_their_order(tmp_path):
    frame = shop()
    frame["day"] = [date.fromisoformat(d).strftime("%d/%m/%Y") for d in frame["day"]]
    _scale(frame, _window(frame, (.6, .65), product="pb"), "revenue", 10)
    assert _repairs(tmp_path, frame, SHOP)[0] == {}


def _eight(row_qty, row_total):
    """Eight supporting rows with quantities 8..12 at 4.00 each, and one more."""
    quantities = ["8", "9", "10", "11", "12", "9", "10", "11"]
    rows = [{"day": str(DAY0 + timedelta(days=i)), "stand": "a", "qty": q,
             "total": _money(int(q) * 4.0 + i / 100)} for i, q in enumerate(quantities)]
    rows.append({"day": str(DAY0 + timedelta(days=20)), "stand": "a",
                 "qty": row_qty, "total": row_total})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("qty,total,repaired", [
    ("12", "480.00", "48.00"),
    ("14", "560.00", "56.00"),  # too large: a little above the eight rows
    ("7", "280.00", None),      # too large and below them: the quantity may be wrong
    ("16", "640.00", None),     # further than eight rows can explain
    ("8", "3.20", None),        # too small and rounded: 31.95 to 32.04 all read 3.20
    ("7", "2.80", None),
    ("14", "5.60", None),       # too small and above them
    ("5", "2.00", None),
])
def test_a_few_rows_leave_a_margin_away_from_the_quantity_explanation(
        tmp_path, qty, total, repaired):
    found, flagged = _repairs(tmp_path, _eight(qty, total), STALL)
    assert flagged == {8}
    assert found == ({8: repaired} if repaired else {})


def test_the_margin_fades_and_never_reaches_past_the_quantity_test():
    values = [slack(n) for n in (1, 2, 4, 8, 20, 50, 1000, 100000)]
    assert values == sorted(values, reverse=True)
    assert max(values) == MARGIN and float(values[-1]) == pytest.approx(1, abs=1e-4)


def _listed(cells):
    """Thirty rows at exactly 4.00 a unit, then rows whose amount cell is given."""
    rows = [{"day": str(DAY0 + timedelta(days=i)), "stand": "main", "qty": str(5 + i % 8),
             "total": _money((5 + i % 8) * 4.0)} for i in range(30)]
    rows += [{"day": str(DAY0 + timedelta(days=40 + 20 * n)), "stand": "main",
              "qty": qty, "total": total} for n, (qty, total) in enumerate(cells)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("qty,total,repaired", [
    ("8", "320.00", "32.00"),
    ("8", "3.20", "32.00"),     # one price for all, so only 32.00 rounds to 3.20
    ("8", "0.32", "32.00"),
    ("8", "320.05", None),      # not a shifted amount: a shift ends in 0
    ("8", "400.00", None),      # 40.00 is not a price of this table
    ("8", "256.00", None),      # eight times, not ten
])
def test_only_an_amount_the_file_determines_is_written(tmp_path, qty, total, repaired):
    found, flagged = _repairs(tmp_path, _listed([(qty, total)]), STALL)
    assert flagged == {30}
    assert found == ({30: repaired} if repaired else {})


@pytest.mark.parametrize("total,repaired", [
    ("3.202", "32.02"),   # more decimals than the column: nothing was lost
    ("3.2016", None),     # no amount with two decimals becomes this
    ("3.20", None),
])
def test_an_unrounded_small_amount_is_restored_and_a_rounded_one_is_not(
        tmp_path, total, repaired):
    frame = _eight("8", total)
    frame.loc[8, "total"] = total
    found, _ = _repairs(tmp_path, frame, STALL)
    assert found == ({8: repaired} if repaired else {})


def test_floating_point_noise_in_a_cell_is_not_a_digit(tmp_path):
    found, _ = _repairs(tmp_path, _listed([("8", "319.99999999999997")]), STALL)
    assert found == {30: "32.00"}


def test_refunds_in_a_group_do_not_stop_its_repairs(tmp_path):
    frame = shop()
    refunds = _pick(frame, .05, 31)
    for row in refunds:
        frame.at[row, "revenue"] = "-" + frame.at[row, "revenue"]
    dirty, hit = frame.copy(), [r for r in _pick(frame, .02, 32) if r not in refunds]
    _scale(dirty, hit, "revenue", 10)
    found, _ = _repairs(tmp_path, dirty, SHOP)
    assert _wrong(found, frame, "revenue") == [] and set(found) <= set(hit)
    assert len(found) > .9 * len(hit)
