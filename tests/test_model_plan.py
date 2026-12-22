"""A plan a real model returned (glm-5.3-flash, on an invented sales table), run
through clean_dataset. Rule plans do not contain what it does."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from agent.llm_planner import LLMPlanner
from agent.skill_registry import SkillRegistry
from mcp_server.mcp_app import clean_dataset
from mcp_server.tools._utils import read_raw
from test_call_protocol import Stub

REPLY = json.loads((Path(__file__).parent / "fixtures" / "glm_plan_reply.json")
                   .read_text(encoding="utf-8"))
PRICE = {"lamp": 20.0, "desk": 150.0, "chair": 45.0}
INTENT = {
    "intent_contract_version": "1",
    "detected_issues": [],
    "analysis": {"resolved_columns": [
        {"name": n, "role": r} for n, r in (
            ("date", "time"), ("region", "dimension"), ("product", "dimension"),
            ("revenue", "metric"), ("units", "metric"))]},
    "column_scope": {"columns": ["date", "region", "product", "revenue", "units"],
                     "profiling": "restrict", "mutation": "advisory"},
    "constraints": {
        "constraint_contract_version": "2",
        "permissions": {"write_columns": ["revenue", "units"],
                        "row_removal": ["exact_duplicate"], "schema_change": False},
        "unit_price_rules": [{
            "rule_id": "sales_unit_price", "amount_column": "revenue",
            "quantity_column": "units", "group_by": ["product"],
            "reference": "group_median", "relative_tolerance": 0.5,
            "min_group_rows": 30, "min_consistent_share": 0.9}],
    },
}


def _table(path: Path) -> str:
    """200 sales rows with two blank amounts and one ten times too large, then
    one exact copy."""
    rows = [["date", "region", "product", "revenue", "units"]]
    for i in range(200):
        product, units = ("lamp", "desk", "chair")[i % 3], i % 7 + 1
        rows.append([f"2021-{i % 6 + 1:02d}-{i % 27 + 1:02d}", ("North", "South")[i % 2],
                     product, f"{PRICE[product] * units:.2f}", str(units)])
    rows[5][3] = rows[17][3] = ""
    rows[30][3] = f"{float(rows[30][3]) * 10:.2f}"
    rows.append(list(rows[50]))
    path.write_text("".join(",".join(r) + "\n" for r in rows))
    return str(path)


def test_the_plan_a_real_model_returned_runs(tmp_path, monkeypatch):
    fake = Stub(REPLY)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    path = _table(tmp_path / "v0.csv")
    result = asyncio.run(clean_dataset(
        path, run_id="r", artifact_root=str(tmp_path), planner_mode="llm",
        intent={**INTENT, "dataset_path": path}))
    assert result["execution_plan"]["planner_mode_used"] == "llm", result
    assert len(fake.requests) == 1
    statuses = {s["mcp_tool"]: s["execution_status"]
                for s in result["execution_plan"]["steps"]}
    assert set(statuses) >= {"validate_data", "compute_metrics", "generate_report"}
    assert set(statuses.values()) == {"executed"}

    before, after = read_raw(path), read_raw(result["cleaned_path"])
    expected = before.iloc[:200].copy()
    for row in (4, 16, 29):  # two blanks filled, one tenfold amount repaired
        expected.loc[row, "revenue"] = \
            f"{PRICE[expected['product'][row]] * int(expected['units'][row]):.2f}"
    assert after.to_dict("list") == expected.to_dict("list")


def test_what_a_model_asks_to_require_is_dropped_and_recorded(tmp_path):
    raw = json.loads(json.dumps(REPLY))
    raw["dropped_requires"] = "not the model's to write"
    order = [s["depends_on"] for s in raw["steps"]]
    plan = LLMPlanner(SkillRegistry("skills"))._postprocess_plan(
        raw, str(tmp_path / "v0.csv"), {}, {}, str(tmp_path))
    assert [s["inputs"]["requires"] for s in plan["steps"]] == [[]] * len(order)
    assert [s["depends_on"] for s in plan["steps"]] == order
    assert plan["dropped_requires"] == [
        {"step_id": s["step_id"], "requires": s["inputs"]["requires"]}
        for s in REPLY["steps"] if s["inputs"]["requires"]]
