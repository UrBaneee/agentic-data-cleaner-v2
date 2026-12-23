"""Code adds the repair a rule calls for when the model's plan leaves it out."""
import asyncio
import json

import pytest

from agent.llm_planner import LLMPlanner
from agent.llm_provider import LLMProvider
from mcp_server.mcp_app import clean_dataset
from mcp_server.tools._utils import read_raw


@pytest.fixture
def model(monkeypatch):
    """The reply the planner's model gives."""
    reply = {"steps": []}
    monkeypatch.setattr(LLMProvider, "generate_json", lambda self, system, user: json.loads(json.dumps(reply)))
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    return reply


def _call(tmp_path, columns=("price", "count", "kind"), write=None, rules=1,
          spread=False, max_rounds=1, **extra):
    amount, quantity, group = columns
    write = [amount] if write is None else write
    path = tmp_path / "t.csv"
    rows = [f"{(10 + (i % 7) * 40 * spread) * (2 + i % 5)}.00,{2 + i % 5},a,{i}" for i in range(60)]
    rows[3] = "500.00,5,a,3"  # ten times 50
    path.write_text(f"{amount},{quantity},{group},n\n" + "\n".join(rows) + "\n")
    rule = {"rule_id": "r", "amount_column": amount, "quantity_column": quantity,
            "group_by": [group], "reference": "group_median", "relative_tolerance": .25,
            "min_group_rows": 30, "min_consistent_share": .9}
    intent = {"intent_contract_version": "1",
              "analysis": {"resolved_columns": [
                  {"name": c, "role": r} for c, r in zip(columns, ("metric", "metric", "dimension"))]},
              "column_scope": {"columns": list(columns), "mutation": "advisory"},
              "constraints": {"constraint_contract_version": "2",
                              "permissions": {"write_columns": write, "row_removal": [],
                                              "schema_change": False},
                              "unit_price_rules": [{**rule, "rule_id": f"r{i}"} for i in range(rules)]}}
    response = asyncio.run(clean_dataset(
        str(path), planner_mode="llm", intent=intent, artifact_root=str(tmp_path / "a"),
        run_id="x", max_rounds=max_rounds, **extra))
    assert not response.get("error_type"), response
    steps = [s for s in response["execution_plan"]["steps"] if s["mutates_dataset"]]
    return response, steps, read_raw(response["cleaned_path"])


@pytest.mark.parametrize("columns", [("price", "count", "kind"), ("金额", "件数", "类别")])
def test_the_repair_is_added_and_says_so(tmp_path, model, columns):
    response, steps, out = _call(tmp_path, columns)
    assert [(s["mcp_tool"], s.get("added_by"), s["execution_status"]) for s in steps] == [
        ("repair_magnitude", "code", "executed")]
    assert steps[0]["rationale"].startswith("Added by code")
    assert out[columns[0]][3] == "50.00"
    assert response["execution_plan"]["planner_mode_used"] == "llm"


def test_it_is_placed_in_order_and_the_models_own_steps_are_not_marked(tmp_path, model):
    model["steps"] = [{"tool": "deduplicate", "params": {}},
                      {"tool": "normalize_dates", "params": {"date_columns": []}},
                      {"tool": "handle_missing", "params": {"strategy": {"categorical": "mode"}}}]
    _, steps, _ = _call(tmp_path)
    names = [s["mcp_tool"] for s in steps]
    assert names == ["handle_missing", "normalize_dates", "repair_magnitude", "deduplicate"]
    assert [s.get("added_by") for s in steps] == [None, None, "code", None]


def test_a_plan_that_has_the_step_gets_no_second_one(tmp_path, model):
    model["steps"] = [{"tool": "repair_magnitude", "params": {}}]
    _, steps, _ = _call(tmp_path)
    assert [(s["mcp_tool"], s.get("added_by")) for s in steps] == [("repair_magnitude", None)]


@pytest.mark.parametrize("case", [dict(write=[]), dict(write=["kind"]), dict(rules=0),
                                  dict(rules=2), dict(spread=True)])
def test_nothing_is_added_where_no_rule_applies(tmp_path, model, case):
    _, steps, out = _call(tmp_path, **case)
    assert "repair_magnitude" not in [s["mcp_tool"] for s in steps]
    assert out["price"][3] == "500.00"


def test_a_later_round_does_not_repair_again(tmp_path, model):
    response, steps, out = _call(tmp_path, max_rounds=3)
    assert out["price"][3] == "50.00"
    assert response["constraint_enforcement"]["rule_results"][0]["rows_repaired"] == 1


def test_the_rule_planner_marks_nothing(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(LLMPlanner, "build_plan", lambda *a, **k: seen.append(1))
    path = tmp_path / "t.csv"
    path.write_text("price\n1\n2\n")
    response = asyncio.run(clean_dataset(str(path), artifact_root=str(tmp_path / "a"), run_id="x"))
    assert not seen
    assert not any("added_by" in s for s in response["execution_plan"]["steps"])


def _skip(columns):
    return [{"tool": "repair_magnitude", "params": {"skip_columns": columns}}]


@pytest.mark.parametrize("columns", [("price", "count", "kind"),
                                     ("Unit Total", "Item Count", "Item Kind")])
def test_a_rule_amount_is_not_skipped_because_the_model_says_so(tmp_path, model, columns):
    model["steps"] = _skip([columns[0], columns[2]])
    response, steps, out = _call(tmp_path, columns)
    assert out[columns[0]][3] == "50.00"
    assert steps[0]["skip_columns_ignored_by_code"] == [columns[0]]
    assert "added_by" not in steps[0] and "removed from skip_columns" in steps[0]["rationale"]
    plan = json.loads(next((tmp_path / "a").rglob("plan_stage2.json")).read_text())
    assert [s["params"]["skip_columns"] for s in plan["steps"]
            if s["mcp_tool"] == "repair_magnitude"] == [[columns[2]]]


def test_a_supplied_plan_keeps_its_skip_columns(tmp_path, model):
    model["steps"] = _skip([])
    _call(tmp_path)
    plan = next((tmp_path / "a").rglob("plan_stage2.json")).read_text()
    preset = json.loads(plan)
    for step in preset["steps"]:
        if step["mcp_tool"] == "repair_magnitude":
            step["params"] = {"skip_columns": ["price"]}
    (tmp_path / "again").mkdir()
    _, steps, out = _call(tmp_path / "again", plan=json.dumps(preset))
    assert out["price"][3] == "500.00"
    assert "skip_columns_ignored_by_code" not in steps[0]


@pytest.mark.parametrize("case", [dict(rules=2), dict(spread=True)])
def test_skip_columns_stand_where_no_rule_applies(tmp_path, model, case):
    model["steps"] = _skip(["price"])
    _, steps, out = _call(tmp_path, **case)
    assert out["price"][3] == "500.00"
    assert not any("skip_columns_ignored_by_code" in s for s in steps)


def test_handle_missing_skip_columns_are_left_as_the_model_wrote_them(tmp_path, model):
    """A known limit: the model can still switch the rule's fill off."""
    model["steps"] = [{"tool": "handle_missing", "params": {
        "strategy": {"categorical": "mode"}, "skip_columns": ["price"]}}]
    _, steps, _ = _call(tmp_path)
    plan = json.loads(next((tmp_path / "a").rglob("plan_stage2.json")).read_text())
    assert [s["params"]["skip_columns"] for s in plan["steps"]
            if s["mcp_tool"] == "handle_missing"] == [["price"]]
