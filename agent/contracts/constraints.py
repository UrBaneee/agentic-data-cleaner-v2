"""The `constraints` block of an intent payload (constraint contract "1", K1-K5).

Its presence turns enforcement on. Anything that does not validate fails the
whole call; nothing ever falls back to "not enforced".
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

CONSTRAINT_CONTRACT_VERSION = "1"
ROW_REMOVAL_KINDS = ("exact_duplicate", "other")
COLUMN_ROLES = ("metric", "dimension", "time", "filter")

_TOP_KEYS = {"constraint_contract_version", "permissions", "unit_price_rules"}
_PERMISSION_KEYS = {"write_columns", "row_removal", "schema_change"}
_RULE_KEYS = {"rule_id", "amount_column", "quantity_column", "group_by", "reference",
              "relative_tolerance", "min_group_rows", "min_consistent_share"}


class InvalidConstraints(ValueError):
    error_type = "invalid_constraints"


def has_constraints(intent: Any) -> bool:
    return isinstance(intent, dict) and "constraints" in intent


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidConstraints(message)


def _keys(value: Any, expected: set, where: str) -> None:
    _require(isinstance(value, dict), f"{where} must be an object")
    missing, extra = expected - set(value), set(value) - expected
    _require(not missing and not extra,
             f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(map(str, extra))}")


def _str_list(value: Any, where: str) -> List[str]:
    _require(isinstance(value, list) and all(isinstance(v, str) for v in value),
             f"{where} must be a list of strings")
    return value


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_constraints(intent: Mapping[str, Any], data_columns: Sequence[str]) -> Dict[str, Any]:
    """The constraints block, or InvalidConstraints. Column names match exactly."""
    block = intent.get("constraints")
    _keys(block, _TOP_KEYS, "constraints")
    _require(block["constraint_contract_version"] == CONSTRAINT_CONTRACT_VERSION,
             f"unsupported constraint_contract_version {block['constraint_contract_version']!r}")
    permissions = block["permissions"]
    _keys(permissions, _PERMISSION_KEYS, "permissions")
    write = _str_list(permissions["write_columns"], "permissions.write_columns")
    removal = _str_list(permissions["row_removal"], "permissions.row_removal")
    _require(set(removal) <= set(ROW_REMOVAL_KINDS),
             f"permissions.row_removal allows only {list(ROW_REMOVAL_KINDS)}")
    _require(isinstance(permissions["schema_change"], bool),
             "permissions.schema_change must be true or false")

    data = set(data_columns)
    scope = intent.get("column_scope")
    relevant = _str_list((scope or {}).get("columns") or [] if isinstance(scope, dict) else [],
                         "column_scope.columns")
    analysis = intent.get("analysis")
    resolved = (analysis or {}).get("resolved_columns") if isinstance(analysis, dict) else None
    with_role = {c.get("name") for c in (resolved or [])
                 if isinstance(c, dict) and c.get("role") in COLUMN_ROLES
                 and isinstance(c.get("name"), str)}
    for column in relevant:
        _require(column in data, f"relevant column {column!r} is not in the data")
        _require(column in with_role,
                 f"relevant column {column!r} has no resolved_columns entry with a valid role")
    outside = [c for c in write if c not in relevant]
    _require(not outside, f"write_columns {outside} are not in column_scope.columns")

    rules = block["unit_price_rules"]
    _require(isinstance(rules, list), "unit_price_rules must be a list")
    seen = set()
    for i, rule in enumerate(rules):
        where = f"unit_price_rules[{i}]"
        _keys(rule, _RULE_KEYS, where)
        _require(isinstance(rule["rule_id"], str) and rule["rule_id"] != "",
                 f"{where}.rule_id must be a non-empty string")
        _require(rule["rule_id"] not in seen, f"duplicate rule_id {rule['rule_id']!r}")
        seen.add(rule["rule_id"])
        amount, quantity = rule["amount_column"], rule["quantity_column"]
        group_by = _str_list(rule["group_by"], f"{where}.group_by")
        for column in (amount, quantity, *group_by):
            _require(isinstance(column, str) and column in data,
                     f"{where}: column {column!r} is not in the data")
        _require(amount != quantity, f"{where}: amount and quantity column are the same")
        _require(rule["reference"] == "group_median", f"{where}.reference must be 'group_median'")
        tolerance, share = rule["relative_tolerance"], rule["min_consistent_share"]
        _require(_number(tolerance) and 0 < tolerance <= 0.8,
                 f"{where}.relative_tolerance must be in (0, 0.8]")
        rows = rule["min_group_rows"]
        _require(isinstance(rows, int) and not isinstance(rows, bool) and rows >= 1,
                 f"{where}.min_group_rows must be an integer >= 1")
        _require(_number(share) and 0 < share <= 1,
                 f"{where}.min_consistent_share must be in (0, 1]")
    return block
