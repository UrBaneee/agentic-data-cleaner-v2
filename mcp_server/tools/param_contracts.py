"""Executable parameter contracts for the data-changing tools (C2 / W1).

This module is the authority on what each tool accepts. The `params_schema`
blocks in skills/*.yaml are checked against it by tests. Anything not listed
here, misspelled, or in conflict with the chosen method is rejected with a
message the planner can act on; a method is never switched implicitly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

STRING_OPERATIONS = ("trim", "collapse_whitespace", "strip_nonprintable", "normalize_empty")
NUMERIC_STRATEGIES = ("median", "mean", "zero", "knn")
CATEGORICAL_STRATEGIES = ("mode", "empty", "encode_missing")
IQR_MULTIPLIER_MIN = 1.5


def _str_list(**extra):
    return {"type": "list[str]", **extra}


def _ratio(**extra):
    return {"type": "float", "min": 0.0, "max": 1.0, **extra}


PARAM_CONTRACTS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "clean_strings": {
        "columns": _str_list(nullable=True),
        "operations": _str_list(choices=STRING_OPERATIONS),
        # "none" and null both mean "leave case as it is"
        "case": {"type": "str", "choices": ("lower", "upper", "title", "none"), "nullable": True},
        "case_columns": _str_list(),
        "abbreviation_columns": _str_list(),
    },
    "coerce_types": {
        "numeric_columns": _str_list(),
        "date_columns": _str_list(),
        "skip_columns": _str_list(),
    },
    "normalize_schema": {
        "rename_strategy": {"type": "str", "choices": ("snake_case", "keep")},
    },
    "handle_missing": {
        "strategy": {"type": "object", "keys": {
            "numeric": NUMERIC_STRATEGIES,
            "categorical": CATEGORICAL_STRATEGIES,
        }},
        "skip_columns": _str_list(),
        "null_threshold": _ratio(),
        "knn_neighbors": {"type": "int", "min": 1},
        "id_unique_threshold": _ratio(),
        "mode_dominance_threshold": _ratio(),
    },
    "normalize_dates": {
        "date_columns": _str_list(),
        "output_format": {"type": "str"},
        "dayfirst_columns": _str_list(),
    },
    "repair_magnitude": {
        "skip_columns": _str_list(),
    },
    "deduplicate": {
        "method": {"type": "str", "choices": ("exact", "fuzzy")},
        "subset": _str_list(nullable=True),
        "threshold": {"type": "int", "min": 0, "max": 100},
        "max_comparisons": {"type": "int", "min": 1},
    },
    "handle_outliers": {
        "method": {"type": "str", "choices": ("iqr", "zscore", "quantile_clip")},
        # "cap" is a legacy alias of "clip"
        "action": {"type": "str", "choices": ("clip", "cap", "flag", "remove")},
        "columns": _str_list(nullable=True),
        "skip_columns": _str_list(),
        "iqr_multiplier": {"type": "float", "min": IQR_MULTIPLIER_MIN},
        "lower_q": _ratio(),
        "upper_q": _ratio(),
        "z_threshold": {"type": "float", "min": 0.0},
    },
}

# Keys that travel in step params but are not tool parameters: run_dir is
# injected by the executor; the rule planner annotates two steps with intent.
_INJECTED = ("version_label", "run_dir",)
_ANNOTATIONS = {"handle_missing": ("intent",), "handle_outliers": ("intent",)}
# Set by the executor only; a plan that carries one is rejected.
_EXECUTOR_ONLY = {"coerce_types": ("text_numbers",),
                  "deduplicate": ("raw_text_compare", "compare_as"),
                  "handle_missing": ("rule_fills",),
                  "repair_magnitude": ("repairs",)}


class ParamContractError(ValueError):
    pass


def _check_value(name: str, spec: Mapping[str, Any], value: Any) -> List[str]:
    if value is None:
        return [] if spec.get("nullable") else [f"'{name}' must not be null; omit it instead"]
    kind = spec["type"]
    choices = spec.get("choices")
    if kind == "list[str]":
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            return [f"'{name}' must be a list of strings"]
        bad = [v for v in value if choices and v not in choices]
        return [f"'{name}' has unsupported values {bad}; allowed: {list(choices)}"] if bad else []
    if kind == "str":
        if not isinstance(value, str):
            return [f"'{name}' must be a string"]
        if choices and value not in choices:
            return [f"'{name}'={value!r} is not supported; allowed: {list(choices)}"]
        return []
    if kind == "object":
        keys = spec["keys"]
        if not isinstance(value, dict):
            return [f"'{name}' must be an object with keys {list(keys)}"]
        errors = []
        for k, v in value.items():
            if k not in keys:
                errors.append(f"'{name}.{k}' is not supported; allowed keys: {list(keys)}")
            elif v not in keys[k]:
                errors.append(f"'{name}.{k}'={v!r} is not supported; allowed: {list(keys[k])}")
        return errors
    wanted = (int,) if kind == "int" else (int, float)
    if isinstance(value, bool) or not isinstance(value, wanted):
        return [f"'{name}' must be a number" + (" (integer)" if kind == "int" else "")]
    if "min" in spec and not value >= spec["min"]:
        return [f"'{name}' must be >= {spec['min']}"]
    if "max" in spec and not value <= spec["max"]:
        return [f"'{name}' must be <= {spec['max']}"]
    return []


def _conflicts(tool: str, params: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    if tool == "handle_outliers":
        method = params.get("method", "iqr")
        for name, owner in (("iqr_multiplier", "iqr"), ("lower_q", "quantile_clip"),
                            ("upper_q", "quantile_clip"), ("z_threshold", "zscore")):
            if name in params and method != owner:
                errors.append(
                    f"'{name}' applies only to method='{owner}' but method is '{method}'; "
                    f"set method explicitly or remove '{name}'")
        if not errors and method == "quantile_clip":
            lo, hi = params.get("lower_q", 0.01), params.get("upper_q", 0.99)
            if not lo < hi:
                errors.append("'lower_q' must be smaller than 'upper_q'")
    elif tool == "deduplicate":
        if params.get("method", "exact") == "fuzzy":
            if not params.get("subset"):
                errors.append("method='fuzzy' requires a non-empty 'subset'; "
                              "name the columns or use method='exact'")
        else:
            errors += [f"'{n}' applies only to method='fuzzy'"
                       for n in ("threshold", "max_comparisons") if n in params]
    elif tool == "handle_missing":
        strategy = params.get("strategy") or {}
        if "knn_neighbors" in params and strategy.get("numeric", "median") != "knn":
            errors.append("'knn_neighbors' applies only to strategy.numeric='knn'")
        if (params.get("mode_dominance_threshold")
                and strategy.get("categorical", "mode") != "mode"):
            errors.append("'mode_dominance_threshold' applies only to strategy.categorical='mode'")
    return errors


def param_errors(tool: str, params: Mapping[str, Any], from_plan: bool = False) -> List[str]:
    """Every contract violation in `params` for `tool`; [] for other tools."""
    contract = PARAM_CONTRACTS.get(tool)
    if contract is None:
        return []
    ignored = _INJECTED + _ANNOTATIONS.get(tool, ())
    if not from_plan:
        ignored += _EXECUTOR_ONLY.get(tool, ())
    given = {k: v for k, v in params.items() if k not in ignored}
    errors: List[str] = []
    for name, value in given.items():
        if name not in contract:
            errors.append(f"unsupported parameter '{name}'; allowed: {sorted(contract)}")
        else:
            errors += _check_value(name, contract[name], value)
    if not errors:
        errors = _conflicts(tool, given)
    return errors


def validate_params(tool: str, params: Mapping[str, Any]) -> None:
    errors = param_errors(tool, params)
    if errors:
        raise ParamContractError(f"{tool}: " + "; ".join(errors))
