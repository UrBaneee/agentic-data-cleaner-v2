# tests/test_execution_contract.py
"""
Acceptance tests for clean_dataset's execution contract "2" (V2 task C7a,
appendix I.2.5). Offline: hand-written or rule-planner plans only.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

import agent.runner as runner
from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS, normalize_plan
from agent.llm_planner import LLMPlanner
from agent.skill_registry import SkillRegistry
from mcp_server.client import MCPClient
from mcp_server.mcp_app import clean_dataset, health

STATUSES = {"executed", "skipped", "failed", "unknown"}


def _csv(tmp_path: Path) -> str:
    """Four rows, one of them an exact duplicate (after no cleaning)."""
    path = tmp_path / "in.csv"
    pd.DataFrame({"Name X": [" a", "a", "a", "b "], "v": [1, 1, 1, 2]}).to_csv(path, index=False)
    return str(path)


def _step(i, tool, ref="current", confidence=0.95, on_fail="halt", depends_on=(),
          params=None):
    mutates = tool not in ("validate_data", "compute_metrics")
    return {
        "step_id": f"s{i}",
        "mcp_tool": tool,
        "depends_on": list(depends_on),
        "inputs": {"dataset_ref": ref, "requires": []},
        "params": params or {},
        "effects": {"mutates_dataset": mutates,
                    "produces_new_dataset_version": mutates,
                    "produces_diff": mutates},
        "decision": {"confidence": confidence, "risk_level": "medium", "why": "t"},
        "guards": {"on_guard_fail": on_fail},
    }


def _call(tmp_path, steps, run_id="r"):
    csv = _csv(tmp_path)
    plan = {"plan_id": run_id, "intent": {"dataset_path": csv, "detected_issues": []},
            "global_constraints": DEFAULT_GLOBAL_CONSTRAINTS, "steps": steps}
    return asyncio.run(clean_dataset(
        csv, plan=json.dumps(plan), run_id=run_id, artifact_root=str(tmp_path)))


def _clean(tmp_path, steps, run_id="r"):
    result = _call(tmp_path, steps, run_id)
    assert not result.get("error"), result
    for step in result["execution_plan"]["steps"]:
        assert step["execution_status"] in STATUSES
        assert (step["skip_reason"] is None) == (step["execution_status"] != "skipped")
    return result


def _statuses(result):
    return [(s["execution_status"], s["skip_reason"]) for s in result["execution_plan"]["steps"]]


def _failing_step(i, **kw):
    """A step whose tool raises at run time (parameters are contract-valid)."""
    return _step(i, "deduplicate", params={"subset": ["no_such_column"]}, **kw)


# 1. version key
def test_version_on_response_and_health(tmp_path):
    assert _clean(tmp_path, [_step(1, "deduplicate")])["execution_contract_version"] == "2"
    assert asyncio.run(health())["execution_contract_version"] == "2"


# 2. every status and skip code
def test_status_and_skip_reason_for_each_path(tmp_path):
    result = _clean(tmp_path, [
        _step(1, "clean_strings"),
        _step(2, "deduplicate", confidence=0.1),
        _step(3, "normalize_schema", depends_on=["s2"]),
        _failing_step(4, on_fail="continue_with_warning"),
        _step(5, "validate_data"),
    ])
    assert _statuses(result) == [
        ("executed", None),
        ("skipped", "confidence_gate"),
        ("skipped", "dependency_not_met"),
        ("failed", None),
        ("executed", None),
    ]


# 3. older version refs neither drop changes nor fail
@pytest.mark.parametrize("ref", ["current", "v0_raw", "v1", "v7"])
def test_older_ref_keeps_earlier_changes(tmp_path, ref):
    result = _clean(tmp_path, [_step(1, "deduplicate", "v0_raw"),
                               _step(2, "clean_strings", ref)])
    out = pd.read_csv(result["cleaned_path"])
    assert len(out) == 3 and out["Name X"].iloc[0] == "a"


def test_llm_plan_reading_behind_the_latest_version(tmp_path):
    steps = [_step(1, "deduplicate", "v0_raw"), _step(2, "clean_strings", "v1"),
             _step(3, "normalize_schema", "v1")]
    planner = LLMPlanner(SkillRegistry.load_default())
    csv = _csv(tmp_path)
    plan = planner._postprocess_plan(
        {"steps": steps}, csv, {"dataset_path": csv, "detected_issues": []},
        DEFAULT_GLOBAL_CONSTRAINTS, str(tmp_path))
    result = _clean(tmp_path, plan["steps"])
    out = pd.read_csv(result["cleaned_path"])
    assert len(out) == 3 and out["name_x"].iloc[0] == "a"


@pytest.mark.parametrize("first", [
    _step(1, "deduplicate", confidence=0.1),
    _failing_step(1, on_fail="continue_with_warning"),
])
@pytest.mark.parametrize("second", ["clean_strings", "validate_data"])
def test_ref_to_a_version_never_produced(tmp_path, first, second):
    result = _clean(tmp_path, [json.loads(json.dumps(first)), _step(2, second, "v1")])
    assert _statuses(result)[1] == ("executed", None)


def test_rejected_refs_are_still_rejected(tmp_path):
    plan = {"steps": [_step(1, "deduplicate", "/etc/hosts")]}
    assert normalize_plan(plan)["steps"][0]["inputs"]["dataset_ref"] == "/etc/hosts"
    assert _call(tmp_path, plan["steps"])["error"] is True


# 4. a mutating tool that writes no new version
@pytest.fixture(params=["missing", "not_a_file", "same_as_input"])
def no_new_version(request, monkeypatch):
    original = MCPClient.call_tool

    def call_tool(self, tool_name, inputs=None, params=None):
        out = original(self, tool_name, inputs=inputs, params=params)
        if tool_name == "clean_strings":
            if request.param == "missing":
                out.pop("output_dataset_path")
            elif request.param == "not_a_file":
                out["output_dataset_path"] += ".gone"
            else:
                out["output_dataset_path"] = inputs["dataset_path"]
        return out

    monkeypatch.setattr(MCPClient, "call_tool", call_tool)


def test_no_new_version_is_a_failed_step_without_a_diff(tmp_path, no_new_version):
    result = _clean(tmp_path, [_step(1, "clean_strings", on_fail="continue_with_warning")])
    step = result["execution_plan"]["steps"][0]
    assert step["execution_status"] == "failed"
    assert step["rollback_ref"] is None and not step["impact"]["cells_changed"]
    assert result["impact"]["cells_changed"] == 0
    assert result["executed_steps"] == [{"operation": "clean_strings", "status": "failed"}]
    assert result["input_sha256"] == result["output_sha256"]
    log = json.loads(Path(tmp_path / "r" / "run_log_stage2.json").read_text(encoding="utf-8"))
    assert log["diffs"] == []


@pytest.mark.parametrize("on_fail", ["halt", "rollback_and_halt"])
def test_no_new_version_halts_the_call(tmp_path, no_new_version, on_fail):
    assert _call(tmp_path, [_step(1, "clean_strings", on_fail=on_fail)])["error"] is True


# 5. alias and missing effects
def test_alias_without_effects_is_consistent(tmp_path):
    step = _step(1, "remove_duplicates")
    step["effects"] = {}
    result = _clean(tmp_path, [step])
    reported = result["execution_plan"]["steps"][0]
    assert reported["execution_status"] == "executed"
    assert reported["mutates_dataset"] is True
    assert reported["impact"]["rows_removed"] == 1
    assert len(pd.read_csv(result["cleaned_path"])) == result["original_rows"] - 1


# 6. unreadable or missing run log
@pytest.mark.parametrize("damage", [
    lambda p: p.write_text("{"),
    lambda p: p.unlink(),
    lambda p: p.write_text("[]"),
])
def test_unreadable_run_log_reports_unknown(tmp_path, monkeypatch, damage):
    original = runner.run_two_stage

    def run_two_stage(**kwargs):
        summary = original(**kwargs)
        damage(Path(summary["run_log_stage2_path"]))
        return summary

    monkeypatch.setattr(runner, "run_two_stage", run_two_stage)
    result = _clean(tmp_path, [_step(1, "deduplicate", confidence=0.1),
                               _step(2, "clean_strings")])
    assert _statuses(result) == [("unknown", None), ("unknown", None)]


# 7. impact-based high_risk is executed and adopted
def test_impact_high_risk_is_not_blocked(tmp_path):
    result = _clean(tmp_path, [_step(1, "deduplicate")])
    step = result["execution_plan"]["steps"][0]
    assert step["risk_tier"] == "high_risk"
    assert step["escalated_by"] == ["impact_threshold"]
    assert (step["execution_status"], result["needs_review"]) == ("executed", False)
    assert len(pd.read_csv(result["cleaned_path"])) == 3
