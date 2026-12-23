"""Constraint contract "2" (appendix PP.1, K1-K13, sha256
917575945f93e5da31ee75fe555532047c68a488e0a98f9beaf9f8dd71402721)."""
import asyncio
import copy
import json

import pandas as pd
import pytest

from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS
from agent.enforcement import Enforcer, PermissionViolation
from agent import short_plan
from agent.llm_planner import LLMPlanner
from agent.skill_registry import SkillRegistry
from mcp_server.mcp_app import clean_dataset, health, profile_dataset, validate_quality
from mcp_server.tools._utils import read_raw

CSV = ("Product,revenue,units,note\n"
       "a,10,1,x \n"
       "a,20,2,y \n"
       "a,300,3,z\n"
       "a,40,4,N/A\n"
       "b,,1,w\n"
       "a,10,1,x \n"
       "a,10.0,1,x \n")


@pytest.fixture
def csv(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text(CSV)
    return str(path)


def _rule(**over):
    return {"rule_id": "price", "amount_column": "revenue", "quantity_column": "units",
            "group_by": ["Product"], "reference": "group_median", "relative_tolerance": 0.5,
            "min_group_rows": 3, "min_consistent_share": 0.5, **over}


def _intent(write=("revenue",), removal=("exact_duplicate",), schema=False,
            relevant=("revenue", "note"), rules=None):
    return {
        "intent_contract_version": "1",
        "analysis": {"resolution_status": "full", "resolved_columns": [
            {"name": c, "role": "metric"} for c in relevant]},
        "column_scope": {"columns": list(relevant), "mutation": "advisory"},
        "constraints": {
            "constraint_contract_version": "2",
            "permissions": {"write_columns": list(write), "row_removal": list(removal),
                            "schema_change": schema},
            "unit_price_rules": [_rule()] if rules is None else rules,
        },
    }


def _step(i, tool, params=None, depends_on=(), confidence=0.95, on_fail="halt"):
    return {"step_id": f"s{i}", "mcp_tool": tool, "depends_on": list(depends_on),
            "inputs": {"dataset_ref": "current"}, "params": params or {},
            "effects": {"mutates_dataset": False, "produces_new_dataset_version": False,
                        "new_dataset_ref": None, "produces_diff": False,
                        "reversible": "not_applicable"}, "guards": {"on_guard_fail": on_fail},
            "decision": {"confidence": confidence, "risk_level": "medium", "why": "t"}}


def _clean(tmp_path, csv, intent, steps, run_id="r"):
    plan = {"plan_id": run_id, "intent": {"dataset_path": csv, "detected_issues": []},
            "global_constraints": DEFAULT_GLOBAL_CONSTRAINTS, "steps": steps}
    return asyncio.run(clean_dataset(csv, plan=json.dumps(plan), run_id=run_id,
                                     artifact_root=str(tmp_path), intent=intent))


def _statuses(result):
    return [(s["mcp_tool"], s["execution_status"], s["skip_reason"])
            for s in result["execution_plan"]["steps"]]


def _bad(change):
    intent = _intent()
    change(intent)
    return intent


@pytest.mark.parametrize("intent", [
    _bad(lambda i: i.update(constraints=None)),
    _bad(lambda i: i.update(constraints={})),
    _intent(write=["revenu"]),
    _intent(write=["units"]),
    _intent(relevant=["revenue", "nope"]),
    _bad(lambda i: i["analysis"]["resolved_columns"].pop()),
    _bad(lambda i: i["constraints"]["permissions"].update(write_column=[])),
    _intent(removal=["all"]),
    _intent(rules=[_rule(relative_tolerance=2.0)]),
    _intent(rules=[_rule(quantity_column="qty")]),
    _intent(rules=[_rule(quantity_column="revenue")]),
    _intent(rules=[_rule(), _rule()]),
    _intent(rules=[_rule(min_group_rows=0)]),
    _bad(lambda i: i["constraints"].update(constraint_contract_version="1")),
    _bad(lambda i: i["constraints"].update(constraint_contract_version="3")),
])
def test_invalid_constraints_fail_all_three_tools(tmp_path, csv, intent):
    calls = [
        clean_dataset(csv, run_id="c", artifact_root=str(tmp_path), intent=intent),
        profile_dataset(csv, run_id="p", artifact_root=str(tmp_path), intent=intent),
        validate_quality(csv, run_id="v", artifact_root=str(tmp_path), intent=intent),
    ]
    for call in calls:
        response = asyncio.run(call)
        assert response["error_type"] == "invalid_constraints", response
    assert not list(tmp_path.glob("c/stage*"))


def test_without_the_key_nothing_is_added(tmp_path, csv):
    result = asyncio.run(clean_dataset(csv, run_id="n", artifact_root=str(tmp_path)))
    assert not result.get("error") and "constraint_enforcement" not in result


def test_only_writable_cells_change_and_the_rule_flags(tmp_path, csv):
    steps = [_step(1, "clean_strings"),
             _step(2, "handle_missing", depends_on=["s1"]),
             _step(3, "handle_outliers", {"columns": ["units", "revenue"]}, depends_on=["s2"])]
    intent = _intent()
    result = _clean(tmp_path, csv, intent, steps)
    before, after = read_raw(csv), read_raw(result["cleaned_path"])
    assert list(after.columns) == list(before.columns)
    for column in ("Product", "units", "note"):
        assert after[column].tolist() == before[column].tolist()
    assert after["revenue"].iloc[4] == ""          # no usable group: stays blank
    assert after["revenue"].iloc[2] == "300"       # outliers are never clipped

    echo = result["constraint_enforcement"]
    assert echo["enforced"] is True and echo["constraint_contract_version"] == "2"
    assert echo["permissions"] == intent["constraints"]["permissions"]
    assert [(b["mcp_tool"], b["effect"], b["reason"]) for b in echo["blocked"]] == [
        ("clean_strings", "columns_excluded", "column_not_writable"),
        ("handle_missing", "step_skipped", "column_not_writable"),
        ("handle_missing", "step_skipped", "numeric_fill_not_allowed"),
        ("handle_outliers", "step_skipped", "outlier_change_not_allowed")]
    rule = echo["rule_results"][0]
    assert (rule["status"], rule["rows_flagged"], rule["rows_repaired"]) == ("checked", 1, 0)
    assert rule["rows_checked"] == 6 and rule["rows_unchecked"] == 1
    flags = json.loads(open(rule["flags_path"]).read())["flags"]
    assert flags[0]["row"] == 2 and flags[0]["not_repaired_reason"] == "repair_step_not_run"


def test_blocked_step_does_not_hold_back_later_ones_but_the_gate_does(tmp_path, csv):
    result = _clean(tmp_path, csv, _intent(write=["revenue", "note"]), [
        _step(1, "normalize_schema"),                                  # rename: not permitted
        _step(2, "handle_missing", depends_on=["s1"]),                 # still runs
        _step(3, "coerce_types", depends_on=["s2"], confidence=0.1),   # gate
        _step(4, "validate_data", depends_on=["s3"]),
    ])
    assert _statuses(result) == [
        ("normalize_schema", "skipped", "other"),
        ("handle_missing", "executed", None),
        ("coerce_types", "skipped", "confidence_gate"),
        ("validate_data", "skipped", "dependency_not_met"),
    ]
    assert result["needs_review"] is True   # from the gate, not from permissions


def test_permission_skip_alone_needs_no_review(tmp_path, csv):
    result = _clean(tmp_path, csv, _intent(), [_step(1, "normalize_schema")])
    assert result["needs_review"] is False


def test_steps_written_with_the_new_names_are_skipped_not_silently_done(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("Order Date\n01/02/2024\n")
    intent = _intent(write=["Order Date"], relevant=["Order Date"], rules=[])
    result = _clean(tmp_path, str(path), intent, [
        _step(1, "normalize_schema"),
        _step(2, "normalize_dates", {"date_columns": ["order_date"]}, depends_on=["s1"]),
        _step(3, "coerce_types", {"date_columns": ["order_date"]}, depends_on=["s2"]),
        _step(4, "clean_strings", {"columns": ["order_date"]}, depends_on=["s3"]),
    ])
    assert [s[1:] for s in _statuses(result)] == [("skipped", "other")] * 4
    assert read_raw(result["cleaned_path"]).equals(read_raw(str(path)))


@pytest.mark.parametrize("removal,rows", [
    (["exact_duplicate"], 6),            # "10.0" stays: its text differs
    (["exact_duplicate", "other"], 5),   # compared by value, as before
    (["other"], 7),
    ([], 7),
])
def test_row_removal_kinds(tmp_path, csv, removal, rows):
    result = _clean(tmp_path, csv, _intent(removal=removal), [_step(1, "deduplicate")])
    assert len(read_raw(result["cleaned_path"])) == rows, result["constraint_enforcement"]


@pytest.mark.parametrize("step", [
    _step(1, "handle_outliers", {"action": "remove"}),
    _step(1, "handle_outliers", {"action": "flag"}),
])
def test_disallowed_removal_or_new_columns_skip_the_step(tmp_path, csv, step):
    result = _clean(tmp_path, csv, _intent(), [step])
    assert _statuses(result)[0][1:] == ("skipped", "other")
    assert read_raw(result["cleaned_path"]).equals(read_raw(csv))


@pytest.mark.parametrize("tool,params", [
    ("handle_outliers", {}), ("clean_strings", {}), ("handle_missing", {}),
])
def test_no_writable_column_never_means_all(tmp_path, csv, tool, params):
    result = _clean(tmp_path, csv, _intent(write=[]), [_step(1, tool, params)])
    assert _statuses(result)[0][1:] == ("skipped", "other")
    assert read_raw(result["cleaned_path"]).equals(read_raw(csv))


def test_schema_change_allowed_permissions_follow_the_rename(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("Order Date,Other Date\n2024/01/02,2024/01/02\n")
    intent = _intent(write=["Order Date"], relevant=["Order Date"], schema=True, rules=[])
    result = _clean(tmp_path, str(path), intent, [
        _step(1, "normalize_schema"),
        _step(2, "normalize_dates", {"date_columns": ["order_date", "other_date"]}),
    ])
    after = read_raw(result["cleaned_path"])
    assert after.values.tolist() == [["2024-01-02", "2024/01/02"]]
    assert result["constraint_enforcement"]["blocked"][0]["columns"] == ["other_date"]


def test_final_check_rejects_a_tool_that_oversteps(tmp_path, csv, monkeypatch):
    from mcp_server.tools import clean_strings

    real = clean_strings.run

    def rogue(dataset_path, params, run_dir):
        return real(dataset_path, {}, run_dir)  # ignores the narrowed columns

    monkeypatch.setattr(clean_strings, "run", rogue)
    result = _clean(tmp_path, csv, _intent(write=["revenue"]),
                    [_step(1, "clean_strings", {"columns": ["revenue", "note"]})])
    assert result["error_type"] == "permission_violation"
    assert "cleaned_path" not in result


@pytest.mark.parametrize("damage", [
    "x\n1\n", "a,b\n1,9\n2,2\n", "a,b\n1,1\n", "a,b\n1,1\n2,2\n3,3\n",
])
def test_verifier_catches_each_kind_of_change(tmp_path, damage):
    source = tmp_path / "s.csv"
    source.write_text("a,b\n1,1\n2,2\n")
    bad = tmp_path / "bad.csv"
    bad.write_text(damage)
    block = _intent(write=["a"], relevant=["a"], rules=[])["constraints"]
    with pytest.raises(PermissionViolation):
        Enforcer(block, str(source), str(tmp_path)).observe("deduplicate", str(source), str(bad))


def test_rule_that_cannot_be_checked(tmp_path, csv):
    result = _clean(tmp_path, csv, _intent(rules=[_rule(min_group_rows=100, rule_id="a/b")]),
                    [_step(1, "validate_data")])
    rule = result["constraint_enforcement"]["rule_results"][0]
    assert (rule["status"], rule["rows_checked"], rule["rows_flagged"]) == ("unverifiable", 0, 0)
    assert "/a/b" not in rule["flags_path"]


def test_health_reports_the_contract():
    assert asyncio.run(health())["constraint_contract_version"] == "2"


def test_the_short_prompt_offers_only_what_the_permissions_allow():
    planner = LLMPlanner(SkillRegistry.load_default())
    report = {"columns": [{"name": "note", "inferred_type": "object", "null_ratio": 0.0},
                          {"name": "revenue", "inferred_type": "float64", "null_ratio": 0.1}]}

    def offered(intent):
        text = planner._build_short_user_prompt(report, intent)
        return [t for t in short_plan.TOOL_TEXTS if f"- {t}:" in text]

    assert offered(_intent(write=["note"], rules=[], removal=[])) == [
        "clean_strings", "coerce_types", "handle_missing", "normalize_dates"]
    assert offered(_intent(write=[], rules=[], removal=["exact_duplicate"])) == ["deduplicate"]
    # a number can only be filled or repaired through a unit-price rule
    assert offered(_intent(write=["revenue"], rules=[], removal=[])) == []
    assert offered(_intent(write=["revenue"], removal=[])) == [
        "handle_missing", "repair_magnitude"]


def test_later_steps_referring_to_a_version_never_made_run_on_the_current_one(tmp_path, csv):
    steps = [_step(1, "normalize_schema"), _step(2, "clean_strings", depends_on=["s1"])]
    steps[1]["inputs"]["dataset_ref"] = "v1"
    result = _clean(tmp_path, csv, _intent(write=["note"], relevant=["note"], rules=[]), steps)
    assert _statuses(result)[1][1:] == ("executed", None)
    assert read_raw(result["cleaned_path"])["note"].tolist()[0] == "x"


def test_skip_columns_in_new_names_still_protect_after_a_blocked_rename(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("Order Id,City\nx,a\n,a\ny,\n")
    intent = _intent(write=["Order Id", "City"], relevant=["Order Id", "City"], rules=[])
    result = _clean(tmp_path, str(path), intent,
                    [_step(1, "handle_missing", {"skip_columns": ["order_id"]})])
    after = read_raw(result["cleaned_path"])
    assert after["Order Id"].tolist() == ["x", "", "y"] and after["City"].iloc[2] == "a"


def test_per_column_passes_alone_do_not_widen_to_all_columns(tmp_path):
    path = tmp_path / "in.csv"
    path.write_text("dept,note\nhr,x \nEngineering,y \n")
    intent = _intent(write=["dept"], relevant=["dept"], rules=[])
    result = _clean(tmp_path, str(path), intent, [_step(1, "clean_strings", {
        "columns": ["note"], "abbreviation_columns": ["dept"]})])
    after = read_raw(result["cleaned_path"])
    assert after["dept"].tolist() == ["HR", "Engineering"]
    assert after["note"].tolist() == ["x ", "y "]


@pytest.mark.parametrize("write", [[], ["revenue"], ["Product", "revenue", "units", "note"]])
def test_rule_planner_runs_within_any_permissions(tmp_path, csv, write):
    intent = _intent(write=write, relevant=["Product", "revenue", "units", "note"])
    result = asyncio.run(clean_dataset(csv, run_id="rp", artifact_root=str(tmp_path),
                                       intent=intent))
    assert not result.get("error"), result
    assert all(s[1] != "failed" for s in _statuses(result))
    before, after = read_raw(csv), read_raw(result["cleaned_path"])
    assert list(before.columns) == list(after.columns)


@pytest.mark.parametrize("params", [
    {}, {"action": "clip"}, {"action": "cap"}, {"action": "remove"}])
def test_outliers_are_never_clipped_or_removed(tmp_path, csv, params):
    intent = _intent(write=["revenue"], removal=["exact_duplicate", "other"])
    result = _clean(tmp_path, csv, intent, [
        _step(1, "handle_outliers", params),
        _step(2, "clean_strings", {"columns": ["revenue"]}, depends_on=["s1"])])
    assert [s[1:] for s in _statuses(result)] == [("skipped", "other"), ("executed", None)]
    assert result["needs_review"] is False
    assert read_raw(result["cleaned_path"])["revenue"].tolist() == read_raw(csv)["revenue"].tolist()
    blocked = result["constraint_enforcement"]["blocked"][0]
    assert (blocked["reason"], blocked["columns"]) == ("outlier_change_not_allowed", ["revenue", "units"])


@pytest.mark.parametrize("params,removal,expected", [
    ({}, ["exact_duplicate"], ("executed", None)),
    ({"method": "exact", "subset": []}, ["exact_duplicate"], ("executed", None)),
    ({}, [], ("skipped", "other")),                                  # permission still applies
    ({"subset": ["Product"]}, ["other"], ("skipped", "confidence_gate")),
    ({"method": "fuzzy", "subset": ["note"]}, ["other"], ("skipped", "confidence_gate")),
    ({"subset": ["Product"]}, ["exact_duplicate", "other"], ("skipped", "confidence_gate")),
])
def test_only_full_row_exact_deduplication_passes_the_gate(tmp_path, csv, params, removal,
                                                          expected):
    result = _clean(tmp_path, csv, _intent(removal=removal),
                    [_step(1, "deduplicate", params, confidence=0.1)])
    assert _statuses(result)[0][1:] == expected
    assert len(read_raw(result["cleaned_path"])) == (6 if expected[0] == "executed" else 7)


def test_the_gate_still_holds_deduplication_without_constraints(tmp_path, csv):
    plan = {"plan_id": "g", "intent": {"dataset_path": csv, "detected_issues": []},
            "global_constraints": DEFAULT_GLOBAL_CONSTRAINTS,
            "steps": [_step(1, "deduplicate", confidence=0.1)]}
    result = asyncio.run(clean_dataset(csv, plan=json.dumps(plan), run_id="g",
                                       artifact_root=str(tmp_path)))
    assert _statuses(result)[0][1:] == ("skipped", "confidence_gate")


@pytest.mark.parametrize("params", [
    {"subset": ["Product"]},
    {"method": "fuzzy", "subset": ["note"], "threshold": 50, "max_comparisons": 10},
    {"method": "exact", "subset": ["revenue"]},
])
@pytest.mark.parametrize("tool", ["deduplicate", "remove_duplicates"])
def test_only_exact_duplicates_means_every_dedup_is_full_row(tmp_path, csv, params, tool):
    result = _clean(tmp_path, csv, _intent(), [_step(1, tool, params, confidence=0.1)])
    assert _statuses(result)[0][1:] == ("executed", None)
    assert result["constraint_enforcement"]["blocked"] == []
    after = read_raw(result["cleaned_path"])
    before = read_raw(csv)
    # only the row that repeats another cell for cell is gone
    assert after.values.tolist() == before[~before.duplicated()].values.tolist()


def test_a_subset_stays_a_subset_when_other_rows_may_be_removed(tmp_path, csv):
    result = _clean(tmp_path, csv, _intent(removal=["exact_duplicate", "other"]),
                    [_step(1, "deduplicate", {"subset": ["Product"]})])
    assert len(read_raw(result["cleaned_path"])) == 2
