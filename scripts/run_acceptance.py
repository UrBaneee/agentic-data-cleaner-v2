#!/usr/bin/env python3
"""Run the cleaner over acceptance scenarios, offline, with the rule planner.

    python3 scripts/run_acceptance.py SCENARIOS RESULTS

Of each scenario directory only input.csv, rule.json and columns.json are read.
RESULTS/<scenario>/ gets output.csv, row_map.json and flags.json. Only counts
are printed: no scenario names, no contents, no error text.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import json
import logging
import os
import shutil
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
INPUTS = ("input.csv", "rule.json", "columns.json")
OUTPUTS = ("output.csv", "row_map.json", "flags.json")


def build_intent(csv_path: str, rule: dict, roles: dict) -> dict:
    columns = list(roles)
    return {
        "intent_contract_version": "1",
        "dataset_path": csv_path,
        "detected_issues": [],
        "analysis": {"resolution_status": "full", "resolved_columns": [
            {"name": name, "role": role} for name, role in roles.items()]},
        "column_scope": {"columns": columns, "mutation": "advisory"},
        "constraints": {
            "constraint_contract_version": "2",
            "permissions": {"write_columns": [rule["amount_column"]],
                            "row_removal": ["exact_duplicate"], "schema_change": False},
            "unit_price_rules": [rule],
        },
    }


def _quiet() -> None:
    """A worker prints nothing: warnings and tracebacks can quote the data."""
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    sys.path.insert(0, ROOT)


def _scenario(source: str, target: str) -> str:
    """"" when the outputs were written, otherwise a kind of failure."""
    try:
        from mcp_server.mcp_app import clean_dataset

        out = Path(target)
        out.mkdir(parents=True, exist_ok=True)
        for name in OUTPUTS:  # nothing stale may be scored
            with contextlib.suppress(FileNotFoundError):
                (out / name).unlink()
        with tempfile.TemporaryDirectory() as work:
            for name in INPUTS:
                shutil.copyfile(Path(source) / name, Path(work) / name)
            csv_path = str(Path(work) / "input.csv")
            rule = json.loads((Path(work) / "rule.json").read_text(encoding="utf-8"))
            roles = json.loads((Path(work) / "columns.json").read_text(encoding="utf-8"))
            result = asyncio.run(clean_dataset(
                csv_path, run_id="acceptance", artifact_root=work, planner_mode="rule",
                intent=build_intent(csv_path, rule, roles)))
            if result.get("error") or result.get("error_type"):
                return str(result.get("error_type") or "error")
            row_map = json.loads(Path(result["row_map"]["path"]).read_text(encoding="utf-8"))
            report = result["constraint_enforcement"]["rule_results"][0]
            flags = json.loads(Path(report["flags_path"]).read_text(encoding="utf-8"))["flags"]
            shutil.copyfile(result["cleaned_path"], out / "output.csv")
            (out / "row_map.json").write_text(
                json.dumps({"output_to_input": row_map["output_to_input"]}), encoding="utf-8")
            (out / "flags.json").write_text(
                json.dumps([flag["row"] for flag in flags]), encoding="utf-8")
        return ""
    except BaseException as error:  # the name of its class says nothing about the data
        return type(error).__name__


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scenarios")
    parser.add_argument("results")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args(argv)

    names = sorted(entry.name for entry in os.scandir(args.scenarios)
                   if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "input.csv")))
    if not names:
        print("no scenarios found")
        return 2
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_quiet) as pool:
        failures = collections.Counter(pool.map(
            _scenario,
            [os.path.join(args.scenarios, name) for name in names],
            [os.path.join(args.results, name) for name in names]))
    failures.pop("", None)
    print(f"{len(names)} scenarios, {sum(failures.values())} failed")
    for kind, count in sorted(failures.items()):
        print(f"  {kind}: {count}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
