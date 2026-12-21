"""Enforce the permissions of constraint contract "1" (K6, K7) and run the
unit-price check (K8). The check only flags; repairing belongs to C5.

Steps are narrowed before they run, every new version is compared with the one
before it, and the final output is compared with the imported input.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agent.contracts.constraints import CONSTRAINT_CONTRACT_VERSION
from mcp_server.tools._utils import numeric_values, read_raw, typed_view, write_json
from mcp_server.tools.clean_strings import default_columns
from mcp_server.tools.normalize_schema import _to_snake

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,100}$")

NOT_WRITABLE = "column_not_writable"
NO_REMOVAL = "row_removal_not_allowed"
NO_SCHEMA = "schema_change_not_allowed"


class PermissionViolation(RuntimeError):
    error_type = "permission_violation"


def _rows(frame: pd.DataFrame) -> List[tuple]:
    return [tuple(r) for r in frame.to_numpy().tolist()]


class Enforcer:
    def __init__(self, constraints: Dict[str, Any], input_path: str, out_dir: str):
        permissions = constraints["permissions"]
        self.permissions = permissions
        self.rules = constraints["unit_price_rules"]
        self.write = set(permissions["write_columns"])
        self.removal = set(permissions["row_removal"])
        self.schema_change = permissions["schema_change"]
        self.out_dir = Path(out_dir)
        self.input = read_raw(input_path)
        self.positions = list(range(len(self.input)))  # current row -> input row
        self.names = {c: c for c in self.input.columns}  # input name -> current name
        self.blocked: List[Dict[str, Any]] = []

    def _writable(self) -> set:
        return {self.names[c] for c in self.write if c in self.names}

    def _record(self, step_id, tool, effect, reason, columns):
        self.blocked.append({"step_id": step_id, "mcp_tool": tool, "effect": effect,
                             "reason": reason, "columns": list(columns)})

    # ------------------------------------------------------------ narrowing
    def narrow(self, step_id: str, tool: str, params: Dict[str, Any],
               path: str) -> Optional[Dict[str, Any]]:
        """The params to run with, or None when the whole step is not permitted."""

        def skip(reason, columns=()):
            self._record(step_id, tool, "step_skipped", reason, columns)
            return None

        def excluded(columns, reason=NOT_WRITABLE):
            if columns:
                self._record(step_id, tool, "columns_excluded", reason, columns)

        out = dict(params)
        writable = self._writable()
        raw = read_raw(path)
        columns = list(raw.columns)

        # A rename that was not permitted leaves later steps naming columns
        # that do not exist. Keep what they meant to protect protected.
        if not self.schema_change and params.get("skip_columns"):
            meant = set(params["skip_columns"])
            out["skip_columns"] = list(params["skip_columns"]) + [
                c for c in columns if c not in meant and _to_snake(c) in meant]
            params = out.copy()

        if tool == "normalize_schema":
            if params.get("rename_strategy", "snake_case") == "snake_case" and not self.schema_change:
                renamed = [c for c in columns if _to_snake(c) != c]
                if renamed:
                    return skip(NO_SCHEMA, renamed)
            return out

        if tool == "deduplicate":
            exact_all = params.get("method", "exact") == "exact" and not params.get("subset")
            if "exact_duplicate" not in self.removal:
                return skip(NO_REMOVAL)
            if "other" not in self.removal:
                if not exact_all:
                    return skip(NO_REMOVAL)
                out["raw_text_compare"] = True
            return out

        if tool == "handle_outliers":
            action = params.get("action", "clip")
            if action == "flag":
                return out if self.schema_change else skip(NO_SCHEMA)
            if action == "remove":
                return out if "other" in self.removal else skip(NO_REMOVAL)
            view = typed_view(raw)
            skipped = set(params.get("skip_columns", []))
            requested = params.get("columns") or [
                c for c in columns if numeric_values(view[c]) is not None]
            requested = [c for c in requested if c not in skipped]
            allowed = [c for c in requested if c in writable and c in columns]
            denied = [c for c in requested if c not in allowed]
            if not allowed:
                if denied:
                    return skip(NOT_WRITABLE, denied)
                out.pop("columns", None)  # nothing numeric to work on
                return out
            excluded(denied)
            out["columns"] = allowed
            return out

        if tool == "handle_missing":
            view = typed_view(raw)
            skipped = set(params.get("skip_columns", []))
            missing = []
            for c in columns:
                values = numeric_values(view[c])
                if c not in skipped and (view[c] if values is None else values).isna().any():
                    missing.append(c)
            denied = [c for c in missing if c not in writable]
            if missing and len(denied) == len(missing) or not writable:
                return skip(NOT_WRITABLE, denied)
            excluded(denied)
            out["skip_columns"] = sorted(skipped | {c for c in columns if c not in writable})
            return out

        if tool in ("coerce_types", "normalize_dates"):
            keys = [k for k in ("numeric_columns", "date_columns") if params.get(k)]
            if not keys:
                return out
            skipped = set(params.get("skip_columns", []))
            denied: List[str] = []
            kept = 0
            for key in keys:
                out[key] = [c for c in params[key] if c in writable and c in columns]
                denied += [c for c in params[key] if c not in out[key]]
                kept += len([c for c in out[key] if c not in skipped])
            if "dayfirst_columns" in out:
                out["dayfirst_columns"] = [c for c in out["dayfirst_columns"] if c in writable]
            if not kept:
                return skip(NOT_WRITABLE, dict.fromkeys(denied))
            excluded(list(dict.fromkeys(denied)))
            for key in (*keys, "dayfirst_columns"):
                if key in out and not out[key]:
                    del out[key]
            return out

        if tool == "clean_strings":
            requested = list(params.get("columns") or default_columns(raw))
            extra = {k: list(params.get(k) or []) for k in ("case_columns", "abbreviation_columns")}
            allowed = [c for c in requested if c in writable and c in columns]
            for key, names in extra.items():
                out.pop(key, None)
                kept_names = [c for c in names if c in writable and c in columns]
                if kept_names:
                    out[key] = kept_names
            everything = dict.fromkeys([*requested, *extra["case_columns"],
                                        *extra["abbreviation_columns"]])
            denied = [c for c in everything if c not in writable or c not in columns]
            others = dict.fromkeys([*out.get("case_columns", []),
                                    *out.get("abbreviation_columns", [])])
            if not allowed and not others:
                return skip(NOT_WRITABLE, denied) if denied else out
            excluded(denied)
            if allowed:
                out["columns"] = allowed
            else:  # only the per-column passes are left; [] would mean "all"
                out["columns"], out["operations"], out["case"] = list(others), [], None
            return out

        return skip(NOT_WRITABLE)  # an unknown data-changing tool gets nothing

    # ------------------------------------------------------------ verifying
    def observe(self, tool: str, before_path: str, after_path: str) -> None:
        """Compare a new version with the one before it."""
        before, after = read_raw(before_path), read_raw(after_path)
        old, new = list(before.columns), list(after.columns)
        rename = {c: c for c in old}
        if old != new:
            if not self.schema_change:
                raise PermissionViolation(f"{tool} changed the column names or order")
            if tool == "normalize_schema" and len(old) == len(new):
                rename = dict(zip(old, new))
            elif new[:len(old)] != old:
                raise PermissionViolation(f"{tool} removed or reordered columns")
        if len(after) > len(before):
            raise PermissionViolation(f"{tool} added rows")

        if len(after) == len(before):
            writable = self._writable()
            for column in old:
                if column not in writable and not np.array_equal(
                        before[column].to_numpy(), after[rename[column]].to_numpy()):
                    raise PermissionViolation(f"{tool} changed values in {column!r}")
        else:
            # Row-removing steps edit nothing, so the output is a subsequence.
            source, kept, i = _rows(before), [], 0
            for row in _rows(after[[rename[c] for c in old]]):
                while i < len(source) and source[i] != row:
                    i += 1
                if i == len(source):
                    raise PermissionViolation(f"{tool} both removed rows and changed values")
                kept.append(i)
                i += 1
            retained = {source[i] for i in kept}
            keep = set(kept)
            kinds = {"exact_duplicate" if row in retained else "other"
                     for i, row in enumerate(source) if i not in keep}
            if not kinds <= self.removal:
                raise PermissionViolation(
                    f"{tool} removed rows of kind {sorted(kinds - self.removal)}")
            self.positions = [self.positions[i] for i in kept]

        self.names = {k: rename.get(v, v) for k, v in self.names.items()}

    def verify_output(self, output_path: str) -> None:
        """K6 on the whole call: final output against the imported input."""
        output = read_raw(output_path)
        expected = [self.names[c] for c in self.input.columns]
        actual = list(output.columns)
        if actual != expected and not (self.schema_change and actual[:len(expected)] == expected):
            raise PermissionViolation("output columns differ from the input")
        if len(output) != len(self.positions):
            raise PermissionViolation("output row count does not match the recorded removals")
        for column in self.input.columns:
            if column in self.write:
                continue
            source = self.input[column].to_numpy()[self.positions]
            if not np.array_equal(source, output[self.names[column]].to_numpy()):
                raise PermissionViolation(f"values changed in non-writable column {column!r}")

    # ------------------------------------------------------- unit-price rules
    def check_rules(self) -> List[Dict[str, Any]]:
        return [self._check_rule(rule) for rule in self.rules]

    def _check_rule(self, rule: Dict[str, Any]) -> Dict[str, Any]:
        data = self.input
        amount = pd.to_numeric(data[rule["amount_column"]], errors="coerce")
        quantity = pd.to_numeric(data[rule["quantity_column"]], errors="coerce")
        usable = np.isfinite(amount) & np.isfinite(quantity) & (quantity > 0)
        for column in rule["group_by"]:
            usable &= data[column] != ""
        price = (amount[usable] / quantity[usable]).abs()
        if rule["group_by"]:
            groups = price.groupby([data.loc[usable, c] for c in rule["group_by"]])
            median, size = groups.transform("median"), groups.transform("size")
        else:
            median = pd.Series(price.median(), index=price.index)
            size = pd.Series(len(price), index=price.index)
        checkable = (size >= rule["min_group_rows"]) & (median != 0)
        price, median = price[checkable], median[checkable]
        consistent = (price / median - 1).abs() <= rule["relative_tolerance"]
        checked = int(len(price))
        status = ("checked" if checked and consistent.mean() >= rule["min_consistent_share"]
                  else "unverifiable")

        if status != "checked":
            why = "rule_unverifiable"
        elif rule["amount_column"] not in self.write:
            why = "column_not_writable"
        else:
            why = "repair_not_implemented"
        flags = [{"row": int(i), "observed_unit_price": float(price[i]),
                  "reference_unit_price": float(median[i]), "repaired": False,
                  "not_repaired_reason": why}
                 for i in price.index[~consistent]]
        rule_id = rule["rule_id"]
        stem = rule_id if _SAFE_NAME.match(rule_id) else (
            "rule_" + hashlib.sha256(rule_id.encode("utf-8")).hexdigest()[:16])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        flags_path = (self.out_dir / f"{stem}.flags.json").resolve()
        write_json({"rule_id": rule_id, "status": status, "flags": flags}, flags_path)
        return {"rule_id": rule_id, "status": status, "rows_checked": checked,
                "rows_unchecked": int(len(data) - checked), "rows_flagged": len(flags),
                "rows_repaired": 0, "flags_path": str(flags_path)}

    def report(self) -> Dict[str, Any]:
        return {
            "constraint_contract_version": CONSTRAINT_CONTRACT_VERSION,
            "enforced": True,
            "permissions": self.permissions,
            "blocked": self.blocked,
            "rule_results": self.check_rules(),
        }
