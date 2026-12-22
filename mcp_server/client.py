# mcp_server/client.py

from __future__ import annotations

import os
import json
import shutil
import importlib
import inspect
from dataclasses import is_dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from agent.utils.debug import dprint

JsonDict = Dict[str, Any]


class MCPClient:
    """
    MCP "client" (local mock router).

    Contract:
      call_tool(tool_name, inputs, params) -> dict
    - inputs: usually contains {"dataset_path": "..."} coming from executor._resolve_inputs()
    - params: free-form tool params; executor should inject params["run_dir"] = run_state.run_dir
    """

    # -------------------------
    # Tool alias / canonical map
    # -------------------------
    # Planner may emit different names; canonical is what we route internally.
    TOOL_ALIASES: Dict[str, str] = {
        # profiling
        "profile_dataset": "profile_dataset",
        "profiling": "profile_dataset",
        "profile_after": "profile_after",
        "generate_scorecard": "generate_scorecard",
        "generate_changelog": "generate_changelog",

        # cleaning transforms
        "normalize_schema": "normalize_schema",
        "handle_missing": "handle_missing",
        "deduplicate": "deduplicate",
        "remove_duplicates": "deduplicate",
        "handle_outliers": "handle_outliers",
        "clean_strings": "clean_strings",
        "string_cleaning": "clean_strings",
        "coerce_types": "coerce_types",
        "type_coercion": "coerce_types",
        "normalize_dates": "normalize_dates",
        "repair_magnitude": "repair_magnitude",
        "date_normalization": "normalize_dates",

        # other
        "validate_data": "validate_data",
        "validation": "validate_data",
        "extract_patterns": "extract_patterns",
        "pattern_extraction": "extract_patterns",
        "compute_metrics": "compute_metrics",
        "metrics": "compute_metrics",
        "generate_report": "generate_report",
        "report": "generate_report",
        # rollback tool (optional)
        "rollback": "rollback",
    }

    # Where to look for real tool implementations
    TOOLS_PKG = "mcp_server.tools"

    # -------------------------
    # Public API
    # -------------------------
    def call_tool(
        self,
        tool_name: str,
        inputs: Optional[JsonDict] = None,
        params: Optional[JsonDict] = None,
    ) -> JsonDict:
        inputs = inputs or {}
        params = params or {}

        canonical = self.TOOL_ALIASES.get(tool_name)
        if canonical is None:
            raise ValueError(f"Unknown MCP tool: {tool_name}")

        dprint("[client] tool_name =", tool_name, "canonical =", canonical)
        dprint("[client] params.run_dir =", params.get("run_dir"),
            "type =", type(params.get("run_dir")))

        run_dir = self._resolve_run_dir(params)
        dprint("[client] resolved run_dir =", run_dir)

        self._ensure_dirs(run_dir)

        # dataset_path may live in inputs OR params (compat)
        dataset_path = inputs.get("dataset_path") or params.get(
            "dataset_path") or params.get("path")

        if canonical in {"profile_dataset", "normalize_schema", "handle_missing", "deduplicate", "handle_outliers", "clean_strings", "coerce_types", "normalize_dates", "repair_magnitude"}:
            if not dataset_path:
                raise ValueError(
                    f"{canonical} requires dataset_path in inputs['dataset_path'] (or params).")
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        out = self._try_call_real_tool(canonical, inputs=inputs, params={
                                    **params, "run_dir": run_dir})
        if out is not None:
            return self._jsonify(out)

        # 2) fallback to built-in mocks
        if canonical == "profile_dataset":
            prof = self._mock_profiling(dataset_path)
            report_path = self._write_profile_report(run_dir, prof)
            prof["report_path"] = report_path
            return self._jsonify(prof)

        if canonical in {"normalize_schema", "handle_missing", "deduplicate", "handle_outliers", "clean_strings", "coerce_types", "normalize_dates", "repair_magnitude"}:
            return self._jsonify(
                self._mock_dataset_transform(
                    dataset_path=dataset_path,
                    run_dir=run_dir,
                    op=canonical,
                )
            )

        if canonical == "validate_data":
            return {
                "validation_passed": True,
                "violations": [],
                "report_path": self._write_json(
                    os.path.join(run_dir, "reports", "validation_report.json"),
                    {"validation_passed": True, "violations": [],
                        "generated_at": self._utc_now()},
                ),
            }

        if canonical == "extract_patterns":
            return {
                "detected_patterns": ["mock_pattern"],
                "common_issues": ["mock_issue"],
                "report_path": self._write_json(
                    os.path.join(run_dir, "reports", "pattern_report.json"),
                    {"detected_patterns": ["mock_pattern"], "common_issues": [
                        "mock_issue"], "generated_at": self._utc_now()},
                ),
            }

        if canonical == "compute_metrics":
            return {
                "data_loss_ratio": 0.05,
                "schema_stability_score": 0.95,
                "reversibility_score": 1.0,
                "report_path": self._write_json(
                    os.path.join(run_dir, "reports", "metrics.json"),
                    {
                        "data_loss_ratio": 0.05,
                        "schema_stability_score": 0.95,
                        "reversibility_score": 1.0,
                        "generated_at": self._utc_now(),
                    },
                ),
            }

        if canonical == "generate_report":
            dprint("[generate_report] run_dir =", run_dir)
            # Always write to stage2/reports/final_report.json (run_dir passed by executor is stage2)
            report_path = self._write_final_report(run_dir, payload={
                                                   "status": "mock report generated", "generated_at": self._utc_now()})
            dprint("[generate_report] wrote report_path =", report_path)
            return {"report_path": report_path}

        if canonical == "rollback":
            # Minimal stub: no-op rollback
            return {"rolled_back": True, "note": "mock rollback (no real action)", "generated_at": self._utc_now()}

        raise ValueError(
            f"Unhandled MCP tool: {tool_name} (canonical={canonical})")

    # -------------------------
    # Real tools dispatch (optional)
    # -------------------------
    def _try_call_real_tool(self, canonical: str, inputs: JsonDict, params: JsonDict) -> Optional[JsonDict]:
        """
        If mcp_server/tools/<canonical>.py exists and defines run()/call()/tool(),
        invoke it. If not present, return None so we fallback to mock.
        """
        mod_name = f"{self.TOOLS_PKG}.{canonical}"
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            return None

        fn = None
        for cand in ("run", "call", "tool"):
            if hasattr(mod, cand) and callable(getattr(mod, cand)):
                fn = getattr(mod, cand)
                break
        if fn is None:
            return None

        # Flexible signature handling
        try:
            sig = inspect.signature(fn)
            kwargs: Dict[str, Any] = {}
            if "inputs" in sig.parameters:
                kwargs["inputs"] = inputs
            if "params" in sig.parameters:
                kwargs["params"] = params
            if "run_dir" in sig.parameters:
                kwargs["run_dir"] = params.get("run_dir")
            if "dataset_path" in sig.parameters:
                kwargs["dataset_path"] = inputs.get(
                    "dataset_path") or params.get("dataset_path")

            # If the function accepts **kwargs, we can safely pass everything
            if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
                kwargs = {"inputs": inputs, "params": params,
                          "run_dir": params.get("run_dir")}

            out = fn(**kwargs)
            if out is None:
                return None
            if not isinstance(out, dict):
                return {"result": out}
            return out
        except NotImplementedError:
            return None
        except Exception:
            # If tool exists but is broken, surface error (don’t silently fallback)
            raise

    # -------------------------
    # Helpers: run_dir / filesystem
    # -------------------------
    def _resolve_run_dir(self, params: JsonDict) -> str:
        dprint("[client] resolve_run_dir params keys =",
            list((params or {}).keys()))

        rd = params.get("run_dir")
        if isinstance(rd, Path):
            rd = str(rd)
        if isinstance(rd, str) and rd:
            dprint("[client] resolved run_dir =", rd)
            return rd

        artifacts = params.get("artifacts")
        if isinstance(artifacts, dict):
            rd2 = artifacts.get("run_dir")
            if isinstance(rd2, Path):
                rd2 = str(rd2)
            if isinstance(rd2, str) and rd2:
                dprint("[client] resolved run_dir =", rd2)
                return rd2

        abd = params.get("artifacts_base_dir")
        if isinstance(abd, Path):
            abd = str(abd)
        if isinstance(abd, str) and abd:
            dprint("[client] resolved run_dir =", abd)
            return abd

        rd_fallback = "artifacts"
        dprint("[client] resolved run_dir =", rd_fallback)
        return rd_fallback

    def _ensure_dirs(self, run_dir: str) -> None:
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "reports"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "data_versions"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "diffs"), exist_ok=True)

    def _utc_now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    # -------------------------
    # Mock implementations
    # -------------------------
    def _mock_profiling(self, dataset_path: str) -> JsonDict:
        # You can later replace with real profiling stats.
        return {
            "dataset_path": dataset_path,
            "row_count": 1000,
            "column_count": 10,
            "columns": [
                {
                    "name": "mock_column",
                    "inferred_type": "string",
                    "null_ratio": 0.1,
                    "unique_ratio": 0.8,
                    "example_values": ["a", "b"],
                }
            ],
            "issues_detected": ["missing_values", "possible_duplicates"],
            "potential_primary_keys": [],
            "generated_at": self._utc_now(),
        }

    def _mock_dataset_transform(self, dataset_path: str, run_dir: str, op: str) -> JsonDict:
        """
        Create:
          - {run_dir}/data_versions/<basename>__<op>.csv
          - {run_dir}/diffs/<basename>__<op>.diff.json
        """
        base = os.path.basename(dataset_path)
        stem, ext = os.path.splitext(base)
        if not ext:
            ext = ".csv"

        out_dataset_path = os.path.join(
            run_dir, "data_versions", f"{stem}__{op}{ext}")
        shutil.copy(dataset_path, out_dataset_path)

        diff_path = os.path.join(run_dir, "diffs", f"{stem}__{op}.diff.json")
        self._write_json(
            diff_path,
            {
                "before": dataset_path,
                "after": out_dataset_path,
                "operation": op,
                "generated_at": self._utc_now(),
                "note": "Mock diff (no real comparison)",
            },
        )

        return {
            "output_dataset_path": out_dataset_path,
            "diff_path": diff_path,
            "generated_at": self._utc_now(),
        }

    # -------------------------
    # Helpers: report writers
    # -------------------------
    def _write_profile_report(self, run_dir: str, prof: JsonDict) -> str:
        # Stage1 convention: stage1/reports/step_01_profile.json
        path = os.path.join(run_dir, "reports", "step_01_profile.json")
        return self._write_json(path, prof)

    def _write_final_report(self, run_dir: str, payload: Optional[JsonDict] = None) -> str:
        # Stage2 convention: stage2/reports/final_report.json
        path = os.path.join(run_dir, "reports", "final_report.json")
        return self._write_json(path, payload or {"status": "mock report generated", "generated_at": self._utc_now()})

    def _write_json(self, path: str, obj: Any) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._jsonify(obj), f, ensure_ascii=False, indent=2)
        return path

    # -------------------------
    # JSON safety
    # -------------------------
    def _jsonify(self, obj: Any) -> Any:
        """
        Make objects JSON-serializable (Path -> str, dataclass -> dict, etc).
        """
        if obj is None:
            return None
        if isinstance(obj, (str, int, float, bool)):
            return obj
        if isinstance(obj, Path):
            return str(obj)
        if is_dataclass(obj):
            return self._jsonify(asdict(obj))
        if isinstance(obj, dict):
            return {str(k): self._jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._jsonify(x) for x in obj]
        # last resort
        return str(obj)
