# agent/contracts/plan.py

from __future__ import annotations

import re
from typing import TypedDict, List, Dict, Any, Optional, Set, Tuple

from mcp_server.tools.param_contracts import param_errors


# =========================================================
# Intent Contract
# =========================================================

class Intent(TypedDict):
    """
    Minimal intent structure used by planner/executor.
    (You can expand this later if needed.)
    """
    dataset_path: str
    detected_issues: List[str]


# =========================================================
# Plan / Step Contract (planner -> executor)
# =========================================================

class StepInputs(TypedDict):
    dataset_ref: str  # e.g. "current" | "v0_raw" | "v1" ...


class StepEffects(TypedDict):
    """
    Keep these REQUIRED to avoid ambiguity.
    Executor can rely on them.
    """
    produces_new_dataset_version: bool
    produces_diff: bool


class PlanStep(TypedDict):
    step_id: str
    mcp_tool: str
    inputs: StepInputs
    params: Dict[str, Any]
    effects: StepEffects
    guards: Dict[str, Any]


class Plan(TypedDict):
    """
    Minimal plan contract that executor relies on.
    Note: Your plan dict may contain extra keys (plan_id, artifacts...),
    TypedDict won't block that at runtime; this is a contract for devs/IDE.
    """
    intent: Intent
    steps: List[PlanStep]


# =========================================================
# Tool / Ref Allow-lists (contract-level)
# =========================================================

# These are "planner semantic tool names".
# MCPClient can still alias them internally.

# The single list of tools that change the data, in pipeline order. Everything
# that needs to know "does this tool write a new dataset version?" reads it
# from here: the planner prompt, the dataset_ref chain fix, both MCP response
# filters and normalize_plan() below. A new data-changing tool goes here.
DATA_MUTATING_TOOLS: Tuple[str, ...] = (
    "clean_strings",
    "coerce_types",
    "normalize_schema",
    "handle_missing",
    "normalize_dates",
    "repair_magnitude",
    "deduplicate",
    "handle_outliers",
)

# Tools a plan may only name when the request carries a unit-price rule.
RULE_TOOLS: Tuple[str, ...] = ("repair_magnitude",)

# Accepted on input, rewritten to the canonical name before execution.
MUTATING_TOOL_ALIASES: Dict[str, str] = {
    "remove_duplicates": "deduplicate",
}

READ_ONLY_TOOLS: Tuple[str, ...] = (
    "profile_dataset",
    "extract_patterns",
    "validate_data",
    "compute_metrics",
    "generate_report",
)

READ_ONLY_TOOL_ALIASES: Dict[str, str] = {
    "profiling": "profile_dataset",
}

AVAILABLE_TOOLS: Set[str] = {
    *DATA_MUTATING_TOOLS,
    *MUTATING_TOOL_ALIASES,
    *READ_ONLY_TOOLS,
    *READ_ONLY_TOOL_ALIASES,
}


# Why the executor did not run a step (execution contract "2", H4).
SKIP_CONFIDENCE_GATE = "confidence_gate"
SKIP_DEPENDENCY_NOT_MET = "dependency_not_met"
SKIP_OTHER = "other"
SKIP_REASON_CODES: Tuple[str, ...] = (
    SKIP_CONFIDENCE_GATE, SKIP_DEPENDENCY_NOT_MET, SKIP_OTHER)


def normalize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make a plan from any source (rule planner, LLM, caller-supplied preset)
    safe to execute. Edits the plan in place and returns it; idempotent.

    1. Data-changing tool aliases become the canonical name, so the confidence
       gate, the dataset_ref chain fix and the response filters all see it.
    2. A data-changing step always produces a new dataset version and a diff,
       whatever the plan said: otherwise the tool runs and its output is
       silently dropped. It is also reported as mutating the dataset.
    3. Every step reads the current version, whatever older version it names:
       reading an older one would drop the changes made since (a mutating
       step) or fail because that version was never produced.

    A dataset_ref that validate_plan() would reject is left as it is.

    Malformed steps are left alone for validate_plan() to reject.
    """
    steps = plan.get("steps") if isinstance(plan, dict) else None
    if not isinstance(steps, list):
        return plan

    for step in steps:
        if not isinstance(step, dict):
            continue
        inputs = step.get("inputs")
        if isinstance(inputs, dict):
            ref = inputs.get("dataset_ref")
            if isinstance(ref, str) and VALID_DATASET_REF_PATTERN.match(ref):
                inputs["dataset_ref"] = "current"
        if not isinstance(step.get("mcp_tool"), str):
            continue
        tool = MUTATING_TOOL_ALIASES.get(step["mcp_tool"], step["mcp_tool"])
        if tool not in DATA_MUTATING_TOOLS:
            continue
        step["mcp_tool"] = tool
        effects = step.get("effects")
        if isinstance(effects, dict):
            effects["mutates_dataset"] = True
            effects["produces_new_dataset_version"] = True
            effects["produces_diff"] = True

    return plan


# Default planner confidence gates. Shared by every planner entry point
# (agent/runner.py::run_two_stage and mcp_server/mcp_app.py::get_cleaning_plan)
# so the two never drift apart.
DEFAULT_GLOBAL_CONSTRAINTS: Dict[str, Any] = {
    "min_confidence_to_execute": 0.70,
    "min_confidence_by_tool": {
        "extract_patterns": 0.20,
        "compute_metrics": 0.20,
        "generate_report": 0.20,
        "handle_missing": 0.55,
        "normalize_schema": 0.60,
        "deduplicate": 0.75,
        "handle_outliers": 0.60,
    },
}

# These should match what RunState.resolve_dataset_path can handle.
# Kept as documentation reference; runtime validation uses the regex below.
VALID_DATASET_REFS: Set[str] = {
    "current",
    "initial",
    "raw",
    "v0",
    "v0_raw",
    "v1",
    "v2",
    "v3",
    "v4",
    "v5",
    "v6",
    "v7",
}

# Regex pattern accepts any valid dataset ref including dynamic versions (v4, v5, ...).
VALID_DATASET_REF_PATTERN = re.compile(r"^(current|initial|raw|v\d+|v\d+_raw)$")


# =========================================================
# Runtime Validation (fail fast)
# =========================================================

def validate_plan(plan: Dict[str, Any]) -> None:
    """
    Runtime validation for a plan dict.
    Raise ValueError early with precise messages.
    """

    # ---- top-level ----
    if not isinstance(plan, dict):
        raise ValueError("Plan must be a dict")

    if "intent" not in plan:
        raise ValueError("Plan missing top-level field: 'intent'")

    if "steps" not in plan:
        raise ValueError("Plan missing top-level field: 'steps'")

    if not isinstance(plan["steps"], list):
        raise ValueError("Plan field 'steps' must be a list")

    # ---- intent ----
    intent = plan["intent"]
    if not isinstance(intent, dict):
        raise ValueError("Plan field 'intent' must be a dict")

    if "dataset_path" not in intent:
        raise ValueError("Intent missing field: 'dataset_path'")
    if not isinstance(intent["dataset_path"], str):
        raise ValueError("Intent field 'dataset_path' must be a string")

    if "detected_issues" not in intent:
        raise ValueError("Intent missing field: 'detected_issues'")
    if not isinstance(intent["detected_issues"], list):
        raise ValueError("Intent field 'detected_issues' must be a list")

    # ---- steps ----
    step_ids: Set[str] = set()

    for i, step in enumerate(plan["steps"]):
        if not isinstance(step, dict):
            raise ValueError(f"Step[{i}] must be a dict")

        # required fields
        for field in ("step_id", "mcp_tool", "inputs", "params", "effects", "guards"):
            if field not in step:
                raise ValueError(f"Step[{i}] missing field: '{field}'")

        # step_id
        step_id = step["step_id"]
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError(f"Step[{i}].step_id must be a non-empty string")
        if step_id in step_ids:
            raise ValueError(f"Duplicate step_id detected: '{step_id}'")
        step_ids.add(step_id)

        # mcp_tool
        tool = step["mcp_tool"]
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError(f"Step[{i}].mcp_tool must be a non-empty string")
        if tool not in AVAILABLE_TOOLS:
            raise ValueError(
                f"Step[{i}] uses unknown mcp_tool '{tool}'. "
                f"Allowed: {sorted(AVAILABLE_TOOLS)}"
            )

        # inputs
        inputs = step["inputs"]
        if not isinstance(inputs, dict):
            raise ValueError(f"Step[{i}].inputs must be a dict")

        if "dataset_ref" not in inputs:
            raise ValueError(f"Step[{i}].inputs missing field: 'dataset_ref'")
        dataset_ref = inputs["dataset_ref"]
        if not isinstance(dataset_ref, str) or not dataset_ref.strip():
            raise ValueError(
                f"Step[{i}].inputs.dataset_ref must be a non-empty string")
        if not VALID_DATASET_REF_PATTERN.match(dataset_ref):
            raise ValueError(
                f"Step[{i}] has invalid dataset_ref '{dataset_ref}'. "
                f"Must match pattern: current|initial|raw|v<N>|v<N>_raw"
            )

        # params
        params = step["params"]
        if not isinstance(params, dict):
            raise ValueError(f"Step[{i}].params must be a dict")
        problems = param_errors(tool, params, from_plan=True)
        if problems:
            raise ValueError(f"Step[{i}] ({tool}) params: " + "; ".join(problems))

        # effects (required booleans)
        effects = step["effects"]
        if not isinstance(effects, dict):
            raise ValueError(f"Step[{i}].effects must be a dict")

        for ef in ("produces_new_dataset_version", "produces_diff"):
            if ef not in effects:
                raise ValueError(f"Step[{i}].effects missing field: '{ef}'")
            if not isinstance(effects[ef], bool):
                raise ValueError(f"Step[{i}].effects.{ef} must be a bool")

        # guards
        guards = step["guards"]
        if not isinstance(guards, dict):
            raise ValueError(f"Step[{i}].guards must be a dict")

    _check_repair_order([MUTATING_TOOL_ALIASES.get(s["mcp_tool"], s["mcp_tool"])
                         for s in plan["steps"]])


def _check_repair_order(tools: List[str]) -> None:
    """K9: fills and date normalization, then the repair, then deduplication."""
    if "repair_magnitude" not in tools:
        return
    for i, tool in enumerate(tools):
        if tool != "repair_magnitude":
            continue
        late = sorted({"handle_missing", "normalize_dates"} & set(tools[i + 1:]))
        early = sorted({"deduplicate"} & set(tools[:i]))
        if late or early:
            raise ValueError(
                "repair_magnitude must come after handle_missing and normalize_dates "
                f"and before deduplicate; out of order: {late + early}")


def example_plan() -> Plan:
    """
    A minimal example plan that conforms to this contract.
    """
    return {
        "intent": {
            "dataset_path": "demo_data/crm_export_dirty.csv",
            "detected_issues": ["missing_values", "schema_inconsistency"],
        },
        "steps": [
            {
                "step_id": "profile",
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {
                    "produces_new_dataset_version": False,
                    "produces_diff": False,
                },
                "guards": {},
            },
            {
                "step_id": "normalize_schema",
                "mcp_tool": "normalize_schema",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {
                    "produces_new_dataset_version": True,
                    "produces_diff": True,
                },
                "guards": {},
            },
        ],
    }
