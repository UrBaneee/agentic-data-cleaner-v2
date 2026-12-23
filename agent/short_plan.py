"""The model planner's short form, used when the request carries `constraints`.

The model decides which cleaning tools to run, their parameters and why. Code
writes everything else: the read-only steps, ids, order, dataset refs, effects,
guards and the intent. A step carries no confidence, so the confidence gate has
nothing to hold back, and no depends_on, so one step that does not run does not
silently take the rest with it. Permissions are enforced on the result as on any
other plan.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Sequence

from agent.contracts.plan import (
    DATA_MUTATING_TOOLS, MUTATING_TOOL_ALIASES, READ_ONLY_TOOL_ALIASES,
    READ_ONLY_TOOLS, RULE_TOOLS)
from mcp_server.tools.normalize_schema import _to_snake

SYSTEM_PROMPT = """You choose the cleaning steps for one table. Code adds analysis, validation and reporting steps, runs the plan and enforces the permissions; you only choose among the listed tools and set their parameters.

This is a small selection task. Decide from the facts given and keep your reasoning brief.

Reply with one JSON object and nothing else:
{"steps": [{"tool": "<name from Available tools>", "params": {}, "why": "<at most 12 words>"}]}

- List a tool only when the facts show the problem it fixes. No problem: {"steps": []}.
- List each tool at most once. Order does not matter.
- Every step needs "params" ({} where the tool takes none). Name columns exactly as given. Unknown parameters are rejected."""

TOOL_TEXTS: Dict[str, str] = {
    "clean_strings": 'trims text, turns placeholders such as "N/A" into blanks, unifies case. For padded values, placeholders or inconsistent case. params: {"operations": ["trim", "collapse_whitespace", "strip_nonprintable", "normalize_empty"], "columns": [text columns], "case_columns": [few-valued category columns with inconsistent case]}',
    "coerce_types": 'turns amounts written as text (currency marks, separators, accounting negatives) into numbers and blanks placeholder words; what has two readings is left. For every column with formatted_number_count or placeholder_count that looks numeric and is not a date or a code. params: {"numeric_columns": [...]}',
    "normalize_schema": 'renames columns to snake_case. For names with spaces or mixed case. params: {"rename_strategy": "snake_case"}',
    "handle_missing": 'fills blanks. A blank number is filled only from a unit-price rule, never statistically; other blanks take the most common value. For any blank. params: {"strategy": {"categorical": "mode"}, "skip_columns": [columns to leave blank: blank is meaningful, free text, derived, or mostly empty; never a rule\'s amount column]}. "categorical" is mode, empty or encode_missing.',
    "normalize_dates": 'rewrites dates as YYYY-MM-DD. For a text date column whose formats differ. params: {"date_columns": [...]}',
    "repair_magnitude": 'corrects an amount off by a power of ten, judged against a unit-price rule; code picks the cells. Run it whenever listed. params: {}',
    "deduplicate": 'removes rows identical in every cell. For duplicate rows. params: {"method": "exact"}',
    "handle_outliers": 'adds a column marking extreme values and changes none. params: {"action": "flag", "method": "iqr", "skip_columns": [identifiers, codes and dates]}',
}

# only when the request also allows rows other than exact duplicates to go
FUZZY_TEXT = ' Near-duplicates may also be removed: {"method": "fuzzy", "subset": [columns that identify a record]}.'

# profile keys shown, and only where they say something
_COLUMN_FACTS = (
    "inferred_type", "null_ratio", "unique_ratio", "example_values", "looks_numeric",
    "looks_date", "dayfirst_likely", "is_identifier", "pseudo_null_count",
    "whitespace_padded_count", "case_inconsistent", "abbreviation_casing",
    "formatted_number_count", "placeholder_count")


def available_tools(constraints: Mapping[str, Any], can_repair: bool,
                    columns: List[Mapping[str, Any]]) -> List[str]:
    """The tools the permissions of this request do not rule out."""
    permissions = constraints.get("permissions") or {}
    writable = bool(permissions.get("write_columns"))
    renaming = bool(permissions.get("schema_change"))
    kinds = {c.get("name"): str(c.get("inferred_type")) for c in columns}
    # a column the profile does not describe may hold text
    text = any(not kinds.get(name, "").startswith(("int", "float"))
               for name in permissions.get("write_columns") or [])
    allowed = {
        "clean_strings": text,
        "coerce_types": text,
        "normalize_schema": renaming,
        # a blank number is filled only through a rule
        "handle_missing": text or can_repair,
        "normalize_dates": text,
        "repair_magnitude": can_repair,
        "deduplicate": bool(permissions.get("row_removal")),
        # under constraints it may only mark, and marking adds a column
        "handle_outliers": writable and renaming,
    }
    return [tool for tool in DATA_MUTATING_TOOLS if allowed[tool]]


def user_prompt(report: Mapping[str, Any], intent: Mapping[str, Any],
                can_repair: bool) -> str:
    constraints = intent.get("constraints") or {}
    permissions = constraints.get("permissions") or {}
    roles = {c.get("name"): c.get("role")
             for c in (intent.get("analysis") or {}).get("resolved_columns") or []}
    writable = set(permissions.get("write_columns") or [])

    columns = []
    for column in report.get("columns") or []:
        shown: Dict[str, Any] = {"name": column.get("name")}
        if column.get("name") in roles:
            shown["role"] = roles[column.get("name")]
        if column.get("name") in writable:
            shown["writable"] = True
        for key in _COLUMN_FACTS:
            value = column.get(key)
            if key == "null_ratio" or value not in (None, False, 0, "", []):
                if key in column:
                    shown[key] = round(value, 4) if isinstance(value, float) else value
        columns.append(json.dumps(shown, ensure_ascii=False))

    tools = []
    for name in available_tools(constraints, can_repair, report.get("columns") or []):
        text = TOOL_TEXTS[name]
        if name == "deduplicate" and "other" in (permissions.get("row_removal") or []):
            text += FUZZY_TEXT
        tools.append(f"- {name}: {text}")

    issues = report.get("issues_detected")
    if isinstance(issues, Mapping):
        issues = [*(issues.get("static") or []), *(issues.get("patterns") or [])]
    facts: Dict[str, Any] = {"rows": report.get("row_count"), "issues": issues or []}
    if report.get("duplicates"):
        facts["duplicates"] = {k: v for k, v in report["duplicates"].items() if v is not None}
    if report.get("_note"):
        facts["note"] = report["_note"]

    parts = ["## Available tools", "\n".join(tools) or "(none)",
             "## Table", json.dumps(facts, ensure_ascii=False),
             "## Columns", "\n".join(columns)]
    rules = [{k: r.get(k) for k in ("amount_column", "quantity_column", "group_by")}
             for r in constraints.get("unit_price_rules") or []]
    if rules:
        parts += ["## Unit-price rules", json.dumps(rules, ensure_ascii=False)]
    if intent.get("glossary"):
        parts += ["## Glossary", json.dumps(intent["glossary"], ensure_ascii=False)]
    return "\n".join(parts)


ADDED = "added_by_code"
ADDED_WHY = ("Added by code, not by the model: a unit-price rule of this request "
             "applies and the plan left the step out.")
KEPT_WHY = (" Code, not the model, removed from skip_columns what a unit-price rule "
            "requires to be repaired: ")
REPAIR = "repair_magnitude"


def _override_skips(params: Dict[str, Any], due: Sequence[str]) -> List[str]:
    """Take the columns a rule requires out of the repair's skip_columns,
    under their input or renamed names. Returns what was taken out."""
    skipped = params.get("skip_columns")
    names = {*due, *(_to_snake(c) for c in due)}
    if not isinstance(skipped, list):
        return []
    taken = [c for c in skipped if c in names]
    if taken:
        params["skip_columns"] = [c for c in skipped if c not in names]
    return taken


def expand(reply: Mapping[str, Any], intent: Mapping[str, Any],
           due_repairs: Sequence[str] = ()) -> Dict[str, Any]:
    """The full plan for a short reply. ValueError says what is wrong with it."""
    chosen: Dict[str, Dict[str, Any]] = {}
    for i, step in enumerate(reply["steps"]):
        if not isinstance(step, dict):
            raise ValueError(f"steps[{i}] must be an object")
        tool = step.get("tool") or step.get("mcp_tool")
        if not isinstance(tool, str):
            raise ValueError(f"steps[{i}] has no tool")
        tool = MUTATING_TOOL_ALIASES.get(tool, tool)
        if READ_ONLY_TOOL_ALIASES.get(tool, tool) in READ_ONLY_TOOLS:
            continue  # code adds these
        if tool not in DATA_MUTATING_TOOLS:
            raise ValueError(f"steps[{i}] names unknown tool '{tool}'")
        if tool in chosen:
            raise ValueError(f"'{tool}' is listed twice")
        params = step.get("params")
        if params is None and tool in (*RULE_TOOLS, "deduplicate"):
            params = {}  # their defaults decide nothing
        if not isinstance(params, dict):
            raise ValueError(f"steps[{i}] ({tool}) needs a params object")
        decision = step.get("decision")
        why = step.get("why") or (decision.get("why") if isinstance(decision, dict) else "")
        chosen[tool] = {"params": params, "why": str(why or "")}

    added = bool(due_repairs) and REPAIR not in chosen
    taken: List[str] = []
    if added:
        chosen[REPAIR] = {"params": {}, "why": ADDED_WHY}
    elif due_repairs and REPAIR in chosen:
        params = dict(chosen[REPAIR]["params"])
        taken = _override_skips(params, due_repairs)
        if taken:
            why = chosen[REPAIR]["why"] + KEPT_WHY + ", ".join(taken) + "."
            chosen[REPAIR] = {"params": params, "why": why.strip()}

    order = [tool for tool in DATA_MUTATING_TOOLS if tool in chosen]
    steps = [_step("extract_patterns")]
    steps += [_step(tool, chosen[tool]["params"], chosen[tool]["why"]) for tool in order]
    for step in steps:
        if step["mcp_tool"] == REPAIR and added:
            step["decision"]["signals"] = [ADDED]
        if step["mcp_tool"] == REPAIR and taken:
            step["decision"]["skip_columns_ignored_by_code"] = taken
    if "deduplicate" in chosen:
        steps.append(_step("validate_data"))
    steps += [_step("compute_metrics"), _step("generate_report")]
    for i, step in enumerate(steps, 1):
        step["step_id"] = f"step_{i:02d}_{step['mcp_tool']}"
    return {"intent": dict(intent), "steps": steps}


def _step(tool: str, params: Mapping[str, Any] = None, why: str = "") -> Dict[str, Any]:
    changes = tool in DATA_MUTATING_TOOLS
    if changes:
        on_fail = "halt"
    elif tool == "validate_data":
        on_fail = "rollback_and_halt"
    else:
        on_fail = "continue_with_warning"
    risk = "high" if tool == "deduplicate" else "medium" if changes else "low"
    return {
        "mcp_tool": tool,
        "depends_on": [],
        "inputs": {"dataset_ref": "current", "requires": []},
        "params": dict(params or {}),
        "expected_outputs": [],
        "effects": {
            "mutates_dataset": changes,
            "produces_new_dataset_version": changes,
            "new_dataset_ref": None,
            "produces_diff": changes,
            "reversible": "reversible_with_diff" if changes else "not_applicable",
        },
        # None: nothing was reported, which is not the same as certainty
        "decision": {"why": why or "Added by code.", "signals": [], "assumptions": [],
                     "risk_level": risk, "confidence": None},
        "guards": {"preconditions": [], "postconditions": [], "on_guard_fail": on_fail},
    }
