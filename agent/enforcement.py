"""Enforce the permissions of a constraints block (K6, K7), run the unit-price
check (K8), fill blank amounts from a checked rule and repair an amount scaled
by a power of ten (K9). A broken rule alone never changes a value.

Steps are narrowed before they run, every new version is compared with the one
before it, and the final output is compared with the imported input.
"""
from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agent.contracts.constraints import CONSTRAINT_CONTRACT_VERSION
from agent.repair import repairs
from agent.rule_reading import amounts, blank, declared_values, labels, open_cells, rewritten
from mcp_server.tools._utils import (
    AMBIGUOUS_NULLS, NULL_TOKENS, numeric_values, read_raw, typed_view, write_json)
from mcp_server.tools.clean_strings import default_columns
from mcp_server.tools.number_text import mostly_numbers
from mcp_server.tools.normalize_schema import _to_snake

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,100}$")

NOT_WRITABLE = "column_not_writable"
NO_REMOVAL = "row_removal_not_allowed"
NO_SCHEMA = "schema_change_not_allowed"
NO_OUTLIER_CHANGE = "outlier_change_not_allowed"
NO_NUMERIC_FILL = "numeric_fill_not_allowed"

# cells of a numeric column that count as "no value"
_ABSENT = NULL_TOKENS | AMBIGUOUS_NULLS


class PermissionViolation(RuntimeError):
    error_type = "permission_violation"


def _numeric_columns(raw: pd.DataFrame) -> List[str]:
    view = typed_view(raw)
    return [c for c in raw.columns
            if numeric_values(view[c]) is not None or mostly_numbers(raw[c])]


def _decimals(texts: pd.Series) -> int:
    """The number of decimal places most rows of a column are written with.

    Only non-missing cells that parse as finite numbers count. Trailing zeros
    count, scientific notation is expanded, and the largest wins a tie.
    """
    present = texts[~texts.isin(_ABSENT)]
    finite = present[np.isfinite(pd.to_numeric(present, errors="coerce"))]
    rows: Dict[int, int] = {}
    for text, count in finite.value_counts().items():
        try:
            places = max(0, -Decimal(text.strip()).as_tuple().exponent)
        except InvalidOperation:
            continue
        rows[places] = rows.get(places, 0) + int(count)
    return max(rows, key=lambda places: (rows[places], places), default=0)


def _rows(frame: pd.DataFrame) -> List[tuple]:
    return [tuple(r) for r in frame.to_numpy().tolist()]


class Enforcer:
    def __init__(self, constraints: Dict[str, Any], input_path: str, out_dir: str,
                 roles: Optional[Dict[str, str]] = None, glossary: Any = None):
        permissions = constraints["permissions"]
        self.permissions = permissions
        self.rules = constraints["unit_price_rules"]
        self.write = set(permissions["write_columns"])
        self.removal = set(permissions["row_removal"])
        self.schema_change = permissions["schema_change"]
        self.out_dir = Path(out_dir)
        self.input = read_raw(input_path)
        # what the unit-price rules read; self.input stays the text (K6)
        self.values = self.input.copy()
        for column in {r[k] for r in self.rules for k in ("amount_column", "quantity_column")}:
            self.values[column] = amounts(self.input[column])
        self._declared = declared_values(glossary)
        self._labels: Dict[str, pd.Series] = {}
        self.positions = list(range(len(self.input)))  # current row -> input row
        self.names = {c: c for c in self.input.columns}  # input name -> current name
        self.blocked: List[Dict[str, Any]] = []
        self._checks: Dict[str, Dict[str, Any]] = {}  # rule_id -> K8 result
        # by input column name: cells filled, {input row: (text before, text)}
        self.filled: Dict[str, Dict[int, tuple]] = {}
        self._pending: Dict[str, Dict[int, tuple]] = {}
        self._fill_considered: set = set()  # columns a handle_missing step looked at
        self._output: Optional[pd.DataFrame] = None
        roles = roles or {}  # relevant column -> role (K2)
        self.dimensions = [c for c in self.input.columns if roles.get(c) == "dimension"]
        self.times = [c for c in self.input.columns if roles.get(c) == "time"]
        # as `filled`, for amounts repaired
        self.repaired: Dict[str, Dict[int, tuple]] = {}
        self._pending_repairs: Dict[str, Dict[int, tuple]] = {}
        self._repair_ran: set = set()  # columns a repair step ran on
        self._repair_considered: set = set()

    def _writable(self) -> set:
        return {self.names[c] for c in self.write if c in self.names}

    def _record(self, step_id, tool, effect, reason, columns):
        self.blocked.append({"step_id": step_id, "mcp_tool": tool, "effect": effect,
                             "reason": reason, "columns": list(columns)})

    # ------------------------------------------------------------ narrowing
    def narrow(self, step_id: str, tool: str, params: Dict[str, Any],
               path: str) -> Optional[Dict[str, Any]]:
        """The params to run with, or None when the whole step is not permitted."""
        self._pending, self._pending_repairs = {}, {}
        self._repair_considered = set()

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
            # Neither an estimate nor, unless other rows may go too, a repair
            # may make two records look alike (K6).
            changed = [self.filled]
            if "other" not in self.removal:
                changed.append(self.repaired)
            restore: Dict[str, Dict[str, str]] = {}
            for kind in changed:
                for column, cells in kind.items():
                    restore.setdefault(self.names[column], {}).update(
                        {str(i): cells[row][0]
                         for i, row in enumerate(self.positions) if row in cells})
            if any(restore.values()):
                out["compare_as"] = restore
            return out

        if tool == "repair_magnitude":
            amounts = list(dict.fromkeys(r["amount_column"] for r in self.rules))
            denied = [self.names[c] for c in amounts if c not in self.write]
            if denied and len(denied) == len(amounts):
                return skip(NOT_WRITABLE, denied)
            excluded(denied)
            return {"repairs": self._plan_repairs(raw, set(params.get("skip_columns", [])))}

        if tool == "handle_outliers":
            # Outliers are never capped or removed under constraints, whatever
            # the permissions say. Flagging only adds a column.
            if params.get("action", "clip") == "flag":
                return out if self.schema_change else skip(NO_SCHEMA)
            view = typed_view(raw)
            skipped = set(params.get("skip_columns", []))
            numeric = [c for c in columns if numeric_values(view[c]) is not None]
            requested = [c for c in params.get("columns") or numeric
                         if c in numeric and c not in skipped]
            return skip(NO_OUTLIER_CHANGE, requested)

        if tool == "handle_missing":
            view = typed_view(raw)
            skipped = set(params.get("skip_columns", []))
            missing = []
            for c in columns:
                values = numeric_values(view[c])
                if c not in skipped and (view[c] if values is None else values).isna().any():
                    missing.append(c)
            denied = [c for c in missing if c not in writable]
            # No statistical fill of a numeric column (K6): blanks stay, unless
            # a checked unit-price rule gives the value (K9).
            numeric = _numeric_columns(raw)
            held = [c for c in numeric
                    if c in writable and c not in skipped and view[c].isna().any()]
            categorical = [c for c in missing if c in writable and c not in numeric]
            fills = self._plan_fills(raw, skipped, float(params.get("null_threshold", 1.0)))
            if not categorical and not fills:
                if held:
                    if denied:
                        self._record(step_id, tool, "step_skipped", NOT_WRITABLE, denied)
                    return skip(NO_NUMERIC_FILL, held)
                if missing and len(denied) == len(missing) or not writable:
                    return skip(NOT_WRITABLE, denied)
            excluded(denied)
            excluded(held, NO_NUMERIC_FILL)
            out["skip_columns"] = sorted(
                skipped | set(numeric) | {c for c in columns if c not in writable})
            if fills:
                out["rule_fills"] = fills
            return out

        if tool == "coerce_types":
            out["text_numbers"] = True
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
        if tool == "handle_missing":
            for column, cells in self._pending.items():
                self.filled.setdefault(column, {}).update(cells)
            self._pending = {}
        if tool == "repair_magnitude":
            for column, cells in self._pending_repairs.items():
                self.repaired.setdefault(column, {}).update(cells)
            self._repair_ran |= self._repair_considered
            self._pending_repairs = {}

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
        self._verify_fills(output)
        self._forget_rolled_back(output)
        self._output = output

    def _forget_rolled_back(self, output: pd.DataFrame) -> None:
        where = {row: i for i, row in enumerate(self.positions)}
        for column, cells in self.repaired.items():
            values = pd.to_numeric(output[self.names[column]], errors="coerce").to_numpy()
            self.repaired[column] = {
                row: cell for row, cell in cells.items()
                if row not in where or values[where[row]] == float(cell[1])}

    def _verify_fills(self, output: pd.DataFrame) -> None:
        """A numeric blank of the input has a value now only if a rule put it there."""
        where = {row: i for i, row in enumerate(self.positions)}
        for column, cells in self.filled.items():  # forget fills that were rolled back
            values = output[self.names[column]].to_numpy()
            self.filled[column] = {
                row: cell for row, cell in cells.items()
                if row not in where or values[where[row]] == cell[1]}
        for column in _numeric_columns(self.input):
            was_blank = blank(self.input[column]).to_numpy()[self.positions]
            now_set = ~blank(output[self.names[column]]).to_numpy()
            values = output[self.names[column]].to_numpy()
            cells = self.filled.get(column, {})
            for i in np.flatnonzero(was_blank & now_set):
                cell = cells.get(self.positions[i])
                if cell is None or cell[1] != values[i]:
                    raise PermissionViolation(f"numeric blank filled in {column!r}")

    def number_conversion(self) -> List[Dict[str, Any]]:
        """Per writable column of numbers: what was rewritten and what is left."""
        out = []
        numeric = set(_numeric_columns(self.input))
        output = self.input if self._output is None else self._output
        for column in self.input.columns:
            if column not in self.write or column not in numeric:
                continue
            current = column if self._output is None else self.names[column]
            converted, blanked = rewritten(self.input[column].iloc[self.positions],
                                           output[current])
            unresolved, unconverted = open_cells(output[current])
            if converted or blanked or unresolved or unconverted:
                out.append({"column": column, "converted": converted, "blanked": blanked,
                            "unresolved": unresolved, "unconverted": unconverted})
        return out

    def _label(self, column: str) -> pd.Series:
        if column not in self._labels:
            self._labels[column] = labels(self.input[column], self._declared.get(column, ()))
        return self._labels[column]

    def due_repairs(self) -> List[str]:
        """Amount columns whose repair the request calls for, whoever plans
        (K9 (2)): writable, one checked rule on the column, and not yet
        repaired in this call."""
        amounts = [r["amount_column"] for r in self.rules]
        return [r["amount_column"] for r in self.rules
                if r["amount_column"] in self.write
                and r["amount_column"] not in self._repair_ran
                and amounts.count(r["amount_column"]) == 1
                and self._check(r)["status"] == "checked"]

    # ------------------------------------------------------- unit-price rules
    def check_rules(self) -> List[Dict[str, Any]]:
        return [self._report_rule(rule) for rule in self.rules]

    def _check(self, rule: Dict[str, Any]) -> Dict[str, Any]:
        """K8 on the imported input, and for each blank amount the value K9
        would put there or why there is none."""
        if rule["rule_id"] in self._checks:
            return self._checks[rule["rule_id"]]
        data = self.values
        label = {c: self._label(c) for c in rule["group_by"]}
        amount = pd.to_numeric(data[rule["amount_column"]], errors="coerce")
        quantity = pd.to_numeric(data[rule["quantity_column"]], errors="coerce")
        sized = np.isfinite(quantity) & (quantity > 0)
        grouped = pd.Series(True, index=data.index)
        for column in rule["group_by"]:
            grouped &= label[column] != ""
        usable = np.isfinite(amount) & sized & grouped
        keys = pd.Series(
            list(zip(*[label[c] for c in rule["group_by"]])) if rule["group_by"]
            else [()] * len(data), index=data.index)
        price = (amount[usable] / quantity[usable]).abs()
        groups: Dict[tuple, tuple] = {}  # key -> (median, rows, any negative amount)
        for key, rows in price.groupby(keys[usable], sort=False).groups.items():
            groups[key] = (float(price[rows].median()), len(rows), bool((amount[rows] < 0).any()))
        usable_groups = {k: v for k, v in groups.items()
                         if v[1] >= rule["min_group_rows"] and v[0] != 0}
        median = keys[usable].map({k: v[0] for k, v in usable_groups.items()}).dropna()
        price = price[median.index]
        consistent = (price / median - 1).abs() <= rule["relative_tolerance"]
        checked = int(len(price))
        status = ("checked" if checked and consistent.mean() >= rule["min_consistent_share"]
                  else "unverifiable")

        column = rule["amount_column"]
        ambiguous = sum(r["amount_column"] == column for r in self.rules) > 1
        decimals = _decimals(data[column])
        blanks: Dict[int, tuple] = {}  # input row -> (value text, reference) or (None, reason)
        for row in np.flatnonzero(data[column].isin(_ABSENT).to_numpy()):
            row = int(row)
            group = usable_groups.get(keys[row]) if grouped[row] else None
            if ambiguous:
                blanks[row] = (None, "ambiguous_rule")
            elif not sized[row]:
                blanks[row] = (None, "no_quantity")
            elif group is None:
                blanks[row] = (None, "group_unavailable")
            elif group[2]:
                blanks[row] = (None, "negative_in_group")
            else:
                blanks[row] = (f"{quantity[row] * group[0]:.{decimals}f}", group[0])

        found = {
            "status": status, "checked": checked, "price": price, "median": median,
            "flagged": price.index[~consistent], "blanks": blanks, "groups": groups}
        found["repairs"] = {}
        if status == "checked" and not ambiguous:
            found["repairs"] = repairs(
                data, rule, found, self.dimensions, self.times, _numeric_columns(data), decimals,
                _decimals(data[rule["quantity_column"]]), self.input, self._label)
        self._checks[rule["rule_id"]] = found
        return found

    def _plan_fills(self, raw: pd.DataFrame, skipped: set,
                    null_threshold: float) -> Dict[str, Dict[str, str]]:
        """{current column: {current row: text}} for this handle_missing step."""
        fills: Dict[str, Dict[str, str]] = {}
        for rule in self.rules:
            column = rule["amount_column"]
            current = self.names.get(column)
            if column not in self.write or current not in raw.columns or current in skipped:
                continue
            absent = blank(raw[current]).to_numpy()
            if not absent.any() or absent.mean() > null_threshold:
                continue
            self._fill_considered.add(column)
            check = self._check(rule)
            if check["status"] != "checked":
                continue
            cells = {}
            for i in np.flatnonzero(absent):
                value = check["blanks"].get(self.positions[i], (None, None))[0]
                if value is not None:
                    cells[str(int(i))] = value
                    self._pending.setdefault(column, {})[self.positions[i]] = (
                        raw[current].iat[i], value)
            if cells:
                fills[current] = cells
        return fills

    def _plan_repairs(self, raw: pd.DataFrame,
                      skipped: set) -> Dict[str, Dict[str, str]]:
        """{current column: {current row: text}} for this repair step."""
        planned: Dict[str, Dict[str, str]] = {}
        for rule in self.rules:
            column = rule["amount_column"]
            current = self.names.get(column)
            if column not in self.write or current not in raw.columns or current in skipped:
                continue
            self._repair_considered.add(column)
            check = self._check(rule)
            cells = {}
            for i, row in enumerate(self.positions):
                value = check["repairs"].get(row)
                if value is not None:
                    cells[str(i)] = value
                    self._pending_repairs.setdefault(column, {})[row] = (
                        raw[current].iat[i], value)
            if cells:
                planned[current] = cells
        return planned

    def _report_rule(self, rule: Dict[str, Any]) -> Dict[str, Any]:
        check = self._check(rule)
        status, column = check["status"], rule["amount_column"]
        writable = column in self.write

        if status != "checked":
            why = "rule_unverifiable"
        elif not writable:
            why = "column_not_writable"
        elif column not in self._repair_ran:
            why = "repair_step_not_run"
        else:
            why = "no_unique_repair"
        repaired = self.repaired.get(column, {}) if status == "checked" else {}
        flags = []
        for i in check["flagged"]:
            cell = repaired.get(int(i)) if int(i) in check["repairs"] else None
            flags.append({
                "row": int(i), "observed_unit_price": float(check["price"][i]),
                "reference_unit_price": float(check["median"][i]),
                "repaired": cell is not None,
                "repaired_value": float(cell[1]) if cell else None,
                "not_repaired_reason": None if cell else why})

        cells = self.filled.get(column, {})
        fills, unfilled = [], []
        for row, (value, detail) in check["blanks"].items():
            if status != "checked":
                unfilled.append({"row": row, "reason": "rule_unverifiable"})
            elif not writable:
                unfilled.append({"row": row, "reason": "column_not_writable"})
            elif row in cells:
                fills.append({"row": row, "filled_value": float(cells[row][1]),
                              "reference_unit_price": detail})
            elif column not in self._fill_considered or value is not None:
                unfilled.append({"row": row, "reason": "step_not_run"})
            else:
                unfilled.append({"row": row, "reason": detail})

        rule_id = rule["rule_id"]
        stem = rule_id if _SAFE_NAME.match(rule_id) else (
            "rule_" + hashlib.sha256(rule_id.encode("utf-8")).hexdigest()[:16])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        flags_path = (self.out_dir / f"{stem}.flags.json").resolve()
        write_json({"rule_id": rule_id, "status": status, "flags": flags,
                    "fills": fills, "unfilled": unfilled}, flags_path)

        output = self.input if self._output is None else self._output
        current = column if self._output is None else self.names[column]
        survivors = set(self.positions)
        return {"rule_id": rule_id, "status": status, "rows_checked": check["checked"],
                "rows_unchecked": int(len(self.input) - check["checked"]),
                "rows_flagged": len(flags),
                "rows_repaired": sum(f["repaired"] and f["row"] in survivors for f in flags),
                "rows_filled": sum(entry["row"] in survivors for entry in fills),
                "rows_blank": int(blank(output[current]).sum()),
                "flags_path": str(flags_path)}

    def report(self) -> Dict[str, Any]:
        return {
            "constraint_contract_version": CONSTRAINT_CONTRACT_VERSION,
            "enforced": True,
            "permissions": self.permissions,
            "blocked": self.blocked,
            "rule_results": self.check_rules(),
            "number_conversion": self.number_conversion(),
        }
