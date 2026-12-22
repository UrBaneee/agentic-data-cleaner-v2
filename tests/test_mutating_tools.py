# tests/test_mutating_tools.py
"""
Recurrence tests for the data-changing tool list (V2 task C0b).

Offline: rule planner or hand-written plans only.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from agent.contracts.plan import (
    AVAILABLE_TOOLS,
    DATA_MUTATING_TOOLS,
    RULE_TOOLS,
    DEFAULT_GLOBAL_CONSTRAINTS,
    MUTATING_TOOL_ALIASES,
    READ_ONLY_TOOL_ALIASES,
    READ_ONLY_TOOLS,
    normalize_plan,
)
from agent.llm_planner import LLMPlanner
from agent.planner import CleaningPlanner
from agent.skill_registry import SkillRegistry
from mcp_server.mcp_app import clean_dataset, get_cleaning_plan

TOOLS_DIR = Path(__file__).resolve().parents[1] / "mcp_server" / "tools"

# tool -> params that make it change the CSV below
PARAMS = {
    "clean_strings": {},
    "coerce_types": {"date_columns": ["when"]},
    "normalize_schema": {},
    "handle_missing": {},
    "normalize_dates": {"date_columns": ["when"]},
    "repair_magnitude": {},
    "deduplicate": {},
    "handle_outliers": {"columns": ["score"]},
}


def _csv(tmp_path: Path) -> str:
    path = tmp_path / "in.csv"
    pd.DataFrame({
        "Full Name": [" a", " a", "b", "c", "d", "e"],
        "amount": ["1", "1", "2", "oops", "4", "5"],
        "when": ["March 4 2024"] * 6,
        "score": [1.0, 1.0, 2.0, 3.0, None, 900.0],
    }).to_csv(path, index=False)
    return str(path)


def _step(i, tool, ref="current", confidence=0.95, **effects):
    return {
        "step_id": f"s{i}_{tool}",
        "mcp_tool": tool,
        "depends_on": [],
        "inputs": {"dataset_ref": ref, "requires": []},
        "params": PARAMS.get(MUTATING_TOOL_ALIASES.get(tool, tool), {}),
        "effects": effects,
        "decision": {"confidence": confidence, "risk_level": "medium", "why": "t"},
        "guards": {"on_guard_fail": "halt"},
    }


def _clean(tmp_path, steps, run_id="r"):
    csv = _csv(tmp_path)
    plan = {
        "plan_id": run_id,
        "intent": {"dataset_path": csv, "detected_issues": []},
        "global_constraints": DEFAULT_GLOBAL_CONSTRAINTS,
        "steps": steps,
    }
    result = asyncio.run(clean_dataset(
        csv, plan=json.dumps(plan), run_id=run_id, artifact_root=str(tmp_path)))
    assert not result.get("error"), result
    return result


def test_every_available_tool_is_classified_once():
    groups = [set(DATA_MUTATING_TOOLS), set(MUTATING_TOOL_ALIASES),
              set(READ_ONLY_TOOLS), set(READ_ONLY_TOOL_ALIASES)]
    assert set().union(*groups) == AVAILABLE_TOOLS
    assert sum(len(g) for g in groups) == len(AVAILABLE_TOOLS)
    assert set(MUTATING_TOOL_ALIASES.values()) <= set(DATA_MUTATING_TOOLS)


def test_a_rule_tool_does_nothing_without_a_rule(tmp_path):
    result = _clean(tmp_path, [_step(1, "repair_magnitude")])
    assert [(s["operation"], s["status"]) for s in result["executed_steps"]] == [
        ("repair_magnitude", "skipped")]
    assert result["input_sha256"] == result["output_sha256"]


def test_every_module_that_writes_a_dataset_is_listed():
    writes = re.compile(r"^(?!\s*(#|def )).*(write_csv\(|\.to_csv\()", re.M)
    writers = {p.stem for p in TOOLS_DIR.glob("*.py")
               if p.stem != "_utils" and writes.search(p.read_text(encoding="utf-8"))}
    assert writers == set(DATA_MUTATING_TOOLS)
    # rollback copies a file with shutil; no plan can reach it.
    assert "rollback" not in AVAILABLE_TOOLS


def test_registry_and_params_cover_the_list():
    registry = SkillRegistry.load_default()
    producing = {
        skill["mcp_tool"] for skill in registry.skills.values()
        if skill["effects"]["produces_new_dataset_version"]
    }
    assert producing == set(DATA_MUTATING_TOOLS) == set(PARAMS)


def test_planner_prompt_uses_the_lists():
    prompt = LLMPlanner(SkillRegistry.load_default(), llm_provider=MagicMock())._build_system_prompt()
    plannable = [t for t in DATA_MUTATING_TOOLS if t not in RULE_TOOLS]
    assert f"Steps that mutate data ({', '.join(plannable)}) MUST" in prompt
    assert f"Non-mutating steps ({', '.join(READ_ONLY_TOOLS)}) MUST" in prompt
    assert " → ".join(plannable) in prompt
    assert not any(tool in prompt for tool in RULE_TOOLS)


@pytest.mark.parametrize("tool", [t for t in DATA_MUTATING_TOOLS if t not in RULE_TOOLS])
def test_output_is_adopted_and_reported_even_if_effects_say_no(tmp_path, tool):
    result = _clean(tmp_path, [_step(
        1, tool, produces_new_dataset_version=False, produces_diff=False)])
    assert [(s["operation"], s["status"]) for s in result["executed_steps"]] == [(tool, "executed")]
    assert Path(result["cleaned_path"]).name.endswith(f"__{tool}.csv")
    assert result["input_sha256"] != result["output_sha256"]
    impact = result["impact"]
    assert impact["cells_changed"] or impact["rows_removed"] or impact["columns_added"]


@pytest.mark.parametrize("confidence", [0.72, 0.95])
def test_alias_behaves_like_the_canonical_name(tmp_path, confidence):
    outcomes = []
    for name in ("deduplicate", "remove_duplicates"):
        r = _clean(tmp_path, [_step(1, name, confidence=confidence)], run_id=name)
        outcomes.append((
            r["output_sha256"], r["needs_review"], r["cleaned_rows"],
            [(s["operation"], s["status"]) for s in r["executed_steps"]],
            r["execution_plan"]["steps"][0]["mcp_tool"],
        ))
    assert outcomes[0] == outcomes[1]
    # 0.72 is under deduplicate's 0.75 gate
    assert outcomes[1][1] is (confidence < 0.75)


def test_later_version_refs_resolve_without_new_dataset_ref(tmp_path):
    result = _clean(tmp_path, [
        _step(1, "remove_duplicates", "v0_raw"),
        _step(2, "clean_strings", "v1"),
        _step(3, "normalize_schema", "v2"),
    ])
    out = pd.read_csv(result["cleaned_path"])
    assert len(out) == 5                       # step 1 kept
    assert out["full_name"].iloc[0] == "a"     # step 2 kept


def test_llm_postprocess_fixes_stale_ref_after_alias_without_effects(tmp_path):
    raw = {"steps": [
        {"step_id": "s1", "mcp_tool": "remove_duplicates", "inputs": {"dataset_ref": "v0_raw"}},
        {"step_id": "s2", "mcp_tool": "clean_strings", "inputs": {"dataset_ref": "v0_raw"}},
    ]}
    planner = LLMPlanner(SkillRegistry.load_default(), llm_provider=MagicMock())
    plan = planner._postprocess_plan(
        raw, "x.csv", {"dataset_path": "x.csv", "detected_issues": []},
        DEFAULT_GLOBAL_CONSTRAINTS, str(tmp_path))
    assert [s["mcp_tool"] for s in plan["steps"]] == ["deduplicate", "clean_strings"]
    assert plan["steps"][1]["inputs"]["dataset_ref"] == "current"
    assert all(s["effects"]["produces_new_dataset_version"] for s in plan["steps"])


def test_get_cleaning_plan_returns_every_mutating_tool(tmp_path, monkeypatch):
    names = [*DATA_MUTATING_TOOLS, "remove_duplicates", "compute_metrics"]
    monkeypatch.setattr(CleaningPlanner, "build_plan", lambda self, **kw: {
        "steps": [_step(i, name) for i, name in enumerate(names)]})
    result = asyncio.run(get_cleaning_plan(
        _csv(tmp_path), run_id="p", artifact_root=str(tmp_path)))
    assert [s["operation"] for s in result["steps"]] == [*DATA_MUTATING_TOOLS, "deduplicate"]
    saved = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert "remove_duplicates" not in [s["mcp_tool"] for s in saved["steps"]]


@pytest.mark.parametrize("tool", DATA_MUTATING_TOOLS)
def test_mutating_step_is_reported_as_mutating(tmp_path, tool):
    result = _clean(tmp_path, [_step(1, tool, mutates_dataset=False)])
    assert result["execution_plan"]["steps"][0]["mutates_dataset"] is True


def test_normalize_plan_leaves_read_only_and_malformed_steps():
    plan = {"steps": [
        _step(1, "compute_metrics", produces_new_dataset_version=False, produces_diff=False),
        "not a step",
        {"mcp_tool": ["x"]},
    ]}
    before = json.dumps(plan)
    assert json.dumps(normalize_plan(plan)) == before


def test_version_names_stay_short_over_several_rounds(tmp_path):
    """Names used to grow with every step and failed past 255 characters."""
    import asyncio
    import shutil
    from pathlib import Path

    from mcp_server.mcp_app import clean_dataset

    source = tmp_path / ("x" * 60 + ".csv")
    shutil.copy(Path(__file__).parent.parent / "sample_large_dirty.csv", source)
    result = asyncio.run(clean_dataset(str(source), run_id="long", max_rounds=3,
                                       artifact_root=str(tmp_path / "out")))
    assert not result.get("error"), result
    names = [p.name for p in (tmp_path / "out").rglob("data_versions/*.csv")]
    assert names and max(map(len, names)) < 40
    assert Path(result["cleaned_path"]).name.startswith("r")
