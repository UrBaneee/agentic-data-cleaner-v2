# tests/test_plan_contract.py

import pytest
from agent.contracts.plan import validate_plan, example_plan


# ===== Valid plans =====

def test_example_plan_is_valid():
    plan = example_plan()
    validate_plan(plan)  # should not raise


def test_minimal_plan():
    # Empty steps is valid as long as intent exists
    plan = {
        "intent": {
            "dataset_path": "test.csv",
            "detected_issues": []
        },
        "steps": []
    }
    validate_plan(plan)


# ===== Missing top-level fields =====

def test_plan_missing_intent():
    plan = {"steps": []}
    with pytest.raises(ValueError, match=r"missing top-level field: 'intent'"):
        validate_plan(plan)


def test_plan_missing_steps():
    plan = {
        "intent": {
            "dataset_path": "test.csv",
            "detected_issues": []
        }
    }
    with pytest.raises(ValueError, match=r"missing top-level field: 'steps'"):
        validate_plan(plan)


def test_steps_must_be_list():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": {}  # invalid
    }
    with pytest.raises(ValueError, match=r"field 'steps' must be a list"):
        validate_plan(plan)


# ===== Intent validation =====

def test_intent_missing_dataset_path():
    plan = {
        "intent": {"detected_issues": []},
        "steps": []
    }
    with pytest.raises(ValueError, match=r"Intent missing field: 'dataset_path'"):
        validate_plan(plan)


def test_intent_detected_issues_must_be_list():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": "oops"},
        "steps": []
    }
    with pytest.raises(ValueError, match=r"Intent field 'detected_issues' must be a list"):
        validate_plan(plan)


# ===== Step required fields =====

def test_step_missing_step_id():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": [
            {
                # missing step_id
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
                "guards": {}
            }
        ]
    }
    with pytest.raises(ValueError, match=r"missing field: 'step_id'"):
        validate_plan(plan)


def test_step_missing_dataset_ref():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": [
            {
                "step_id": "s1",
                "mcp_tool": "profile_dataset",
                "inputs": {},  # missing dataset_ref
                "params": {},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
                "guards": {}
            }
        ]
    }
    with pytest.raises(ValueError, match=r"inputs missing field: 'dataset_ref'"):
        validate_plan(plan)


# ===== Invalid values =====

def test_step_with_invalid_tool():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": [
            {
                "step_id": "s1",
                "mcp_tool": "magic_tool",  # invalid
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
                "guards": {}
            }
        ]
    }
    with pytest.raises(ValueError, match=r"uses unknown mcp_tool 'magic_tool'"):
        validate_plan(plan)


def test_step_with_invalid_dataset_ref():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": [
            {
                "step_id": "s1",
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "invalid_ref"},
                "params": {},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
                "guards": {}
            }
        ]
    }
    with pytest.raises(ValueError, match=r"has invalid dataset_ref 'invalid_ref'"):
        validate_plan(plan)


def test_duplicate_step_ids():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": [
            {
                "step_id": "dup",
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
                "guards": {}
            },
            {
                "step_id": "dup",
                "mcp_tool": "normalize_schema",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {"produces_new_dataset_version": True, "produces_diff": True},
                "guards": {}
            }
        ]
    }
    with pytest.raises(ValueError, match=r"Duplicate step_id detected: 'dup'"):
        validate_plan(plan)


def test_effects_wrong_type():
    plan = {
        "intent": {"dataset_path": "test.csv", "detected_issues": []},
        "steps": [
            {
                "step_id": "s1",
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                # invalid
                "effects": {"produces_new_dataset_version": "yes", "produces_diff": False},
                "guards": {}
            }
        ]
    }
    with pytest.raises(ValueError, match=r"must be a bool"):
        validate_plan(plan)
