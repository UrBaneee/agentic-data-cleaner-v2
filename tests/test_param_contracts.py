"""C2 / W1: tool parameter contracts."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from agent.contracts.plan import DATA_MUTATING_TOOLS, RULE_TOOLS, example_plan, validate_plan
from mcp_server.tools import (clean_strings, coerce_types, deduplicate, handle_missing,
                              handle_outliers, normalize_dates, normalize_schema)
from mcp_server.tools.param_contracts import (PARAM_CONTRACTS, ParamContractError,
                                              param_errors)

SKILLS = Path(__file__).resolve().parents[1] / "skills"

CALLS = {
    "clean_strings": lambda p, d, r: clean_strings.run(d, p, r),
    "coerce_types": lambda p, d, r: coerce_types.run(d, p, r),
    "normalize_schema": lambda p, d, r: normalize_schema.run(d, p, r),
    "handle_missing": lambda p, d, r: handle_missing.run(d, p, r),
    "normalize_dates": lambda p, d, r: normalize_dates.run(d, p, r),
    "deduplicate": lambda p, d, r: deduplicate.run(d, p, r),
    "handle_outliers": lambda p, d, r: handle_outliers.run(d, r, p),
}


def test_every_mutating_tool_has_a_contract():
    assert set(PARAM_CONTRACTS) == set(DATA_MUTATING_TOOLS)


def test_skill_yaml_matches_the_code_contract():
    seen = {}
    for path in SKILLS.glob("*.yaml"):
        skill = yaml.safe_load(path.read_text(encoding="utf-8"))
        if skill.get("mcp_tool") in PARAM_CONTRACTS:
            seen[skill["mcp_tool"]] = skill["params_schema"]
    # a rule-only tool has no skill file: those feed the fixed system prompt
    assert set(seen) == set(PARAM_CONTRACTS) - set(RULE_TOOLS)
    for tool, schema in seen.items():
        contract = PARAM_CONTRACTS[tool]
        assert set(schema) == set(contract), tool
        for name, spec in contract.items():
            declared = schema[name]
            assert declared["type"] == spec["type"], (tool, name)
            assert declared.get("enum") == (list(spec["choices"]) if "choices" in spec else None)
            assert declared.get("min") == spec.get("min"), (tool, name)
            assert declared.get("max") == spec.get("max"), (tool, name)
            if "keys" in spec:
                assert declared["keys"] == {k: list(v) for k, v in spec["keys"].items()}


@pytest.mark.parametrize("tool,params,fragment", [
    ("handle_missing", {"remove_duplicates": True}, "unsupported parameter 'remove_duplicates'"),
    ("handle_missing", {"strategy": {"numeric": "drop"}}, "strategy.numeric"),
    ("handle_missing", {"strategy": {"datetime": "drop_row"}}, "strategy.datetime"),
    ("handle_missing", {"knn_neighbors": 3}, "knn_neighbors"),
    ("handle_outliers", {"lower_q": 0.05}, "method='quantile_clip'"),
    ("handle_outliers", {"method": "zscore", "iqr_multiplier": 3}, "method='iqr'"),
    ("handle_outliers", {"iqr_multiplier": 1.0}, ">= 1.5"),
    ("handle_outliers", {"method": "quantile_clip", "lower_q": 0.9, "upper_q": 0.1}, "smaller"),
    ("handle_outliers", {"methd": "iqr"}, "unsupported parameter 'methd'"),
    ("deduplicate", {"method": "fuzzy"}, "subset"),
    ("deduplicate", {"threshold": 90}, "method='fuzzy'"),
    ("deduplicate", {"method": "nearest"}, "not supported"),
    ("clean_strings", {"operations": ["trimm"]}, "unsupported values"),
    ("coerce_types", {"numeric_columns": "price"}, "list of strings"),
    ("normalize_dates", {"dayfirst": True}, "unsupported parameter"),
    ("normalize_schema", {"rename_strategy": "camel"}, "not supported"),
])
def test_bad_params_are_rejected_by_tool_and_plan(tmp_path, tool, params, fragment):
    data = tmp_path / "in.csv"
    pd.DataFrame({"a": [1, 2, None], "b": ["x", "y", "x"]}).to_csv(data, index=False)
    with pytest.raises(ParamContractError) as err:
        CALLS[tool](params, str(data), str(tmp_path / "run"))
    assert fragment in str(err.value)
    assert not list((tmp_path / "run").glob("data_versions/*"))

    plan = example_plan()
    plan["steps"][1].update(mcp_tool=tool, params=params)
    with pytest.raises(ValueError, match=tool):
        validate_plan(plan)


def test_injected_and_annotation_keys_are_accepted():
    assert param_errors("handle_missing", {"run_dir": "r", "intent": {}}) == []
    assert param_errors("handle_outliers", {"run_dir": "r", "intent": {}, "action": "cap"}) == []
    assert param_errors("clean_strings", {"intent": {}})


def test_iqr_multiplier_changes_the_result(tmp_path):
    data = tmp_path / "in.csv"
    pd.DataFrame({"v": [10, 11, 12, 13, 14, 15, 16, 24]}).to_csv(data, index=False)

    def affected(params):
        res = handle_outliers.run(str(data), str(tmp_path / "run"), params)
        return res["change_summary"]["columns_processed"][0]["values_affected"]

    assert affected({}) == 1
    assert affected({"iqr_multiplier": 3.0}) == 0


def test_rule_planner_plans_pass_the_contract(tmp_path):
    from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS
    from agent.planner import CleaningPlanner
    from agent.skill_registry import SkillRegistry
    from mcp_server.tools import profiling

    data = tmp_path / "in.csv"
    pd.DataFrame({
        "Name": [f"person number {i} " for i in range(20)],
        "Age": [30] * 19 + [None],
        "Joined": ["2024-01-02"] * 20,
    }).to_csv(data, index=False)
    profile = profiling.run(str(data), {}, str(tmp_path / "run"))["profile"]
    profile["issues_detected"]["static"].append("near_duplicates")
    plan = CleaningPlanner(SkillRegistry.load_default()).build_plan(
        dataset_path=str(data), profiling_report=profile,
        intent={"dataset_path": str(data), "detected_issues": []},
        global_constraints=DEFAULT_GLOBAL_CONSTRAINTS,
        artifacts_base_dir=str(tmp_path / "art"))
    for step in plan["steps"]:
        assert param_errors(step["mcp_tool"], step["params"]) == [], step
