# agent/executor.py

from __future__ import annotations
import os
import traceback
import json
import re
from pathlib import Path
from typing import Any, Dict

from agent.contracts.plan import (
    DATA_MUTATING_TOOLS,
    RULE_TOOLS,
    SKIP_CONFIDENCE_GATE,
    SKIP_DEPENDENCY_NOT_MET,
    SKIP_OTHER,
    Plan,
    normalize_plan,
    validate_plan,
)
from agent.state import RunState
from mcp_server.client import MCPClient
from agent.utils.debug import dprint
from datetime import datetime, timezone

def _version_label(step: Dict[str, Any], run_state: RunState) -> str:
    """Short name for the version a step writes: round, then position in the plan."""
    match = re.search(r"_r(\d+)$", Path(run_state.run_dir).name)
    position = next(i for i, s in enumerate(run_state.plan["steps"], 1) if s is step)
    return f"r{match.group(1) if match else 1}_s{position:02d}"


class PlanExecutor:
    """
    Execute a Cleaning Plan step-by-step via MCP tools
    and record everything into a Run Log.
    """

    def __init__(self, mcp_client: MCPClient, debug: bool = False, enforcer=None,
                 row_tracker=None):
        self.mcp = mcp_client
        self.debug = debug
        self.enforcer = enforcer  # agent.enforcement.Enforcer, when constraints apply
        self.row_tracker = row_tracker  # agent.row_map.RowTracker
        self._permission_blocked: set = set()

    def execute(
        self,
        plan: Plan,
        initial_dataset_path: str,
        run_dir: str,
        initial_run_root: str | None = None,
    ) -> Dict[str, Any]:
        """
        Main entry: plan -> run_log
        """

        # Every plan passes through here, whoever built it.
        normalize_plan(plan)

        # ===== ✅ Plan Contract validation (fail fast) =====
        try:
            validate_plan(plan)  # runtime check
        except ValueError as e:
            # Avoid printing an enormous plan unless needed
            plan_dump = json.dumps(plan, indent=2, ensure_ascii=False)
            raise RuntimeError(
                "收到的 plan 不符合 Plan Contract:\n"
                f"{e}\n\n"
                "Plan 内容:\n"
                f"{plan_dump}"
            ) from e

        if self.debug:
            # Optional lightweight debug (not full dump)
            step_tools = [s.get("mcp_tool") for s in plan.get("steps", [])]
            print(
                f"[Executor] Plan validated. steps={len(step_tools)} tools={step_tools}")

        # ===== RunState init =====
        run_state = RunState.initialize(
            plan=plan,
            initial_dataset_path=initial_dataset_path,
            run_dir=run_dir,
            initial_run_root=initial_run_root,
        )

        run_state.mark_started()
        self._permission_blocked = set()

        try:
            for step in plan["steps"]:
                self._execute_step(step, run_state)

            run_state.mark_completed()

        except Exception as e:
            run_state.mark_failed(error=str(e))
            raise

        return run_state.to_run_log()

    # =========================
    # Step Execution
    # =========================

    def _execute_step(self, step: Dict[str, Any], run_state: RunState):
        step_id = step["step_id"]
        mcp_tool = step["mcp_tool"]
        
        dprint("[executor] step tool =", mcp_tool)

        if not self._dependencies_satisfied(step, run_state):
            run_state.skip_step(step_id, reason="Dependencies not satisfied",
                                code=SKIP_DEPENDENCY_NOT_MET)
            return

        # When only exact duplicates may be removed, every deduplication runs
        # over the whole row, whatever method or columns the plan gave (K6).
        if (self.enforcer is not None and mcp_tool in ("deduplicate", "remove_duplicates")
                and self.enforcer.removal == {"exact_duplicate"}):
            step["params"] = {"method": "exact"}

        # --- Confidence gate (risk-adaptive) ---
        decision = step.get("decision", {}) or {}
        confidence = decision.get("confidence")
        risk_level = (decision.get("risk_level") or "medium").lower()

        # Global base threshold (keeps your existing config behavior)
        global_base = (run_state.plan or {}).get("global_constraints", {}).get(
            "min_confidence_to_execute", 0.70
        )

        # Risk-adaptive offsets (tunable, deterministic)
        # - low: easier to run
        # - medium: baseline
        # - high: stricter
        risk_offsets = {"low": -0.10, "medium": 0.0, "high": +0.10}
        threshold = float(global_base) + float(risk_offsets.get(risk_level, 0.0))

        # Optional: allow per-tool override (useful when you learn certain tools are safer)
        tool_overrides = (run_state.plan or {}).get("global_constraints", {}).get(
            "min_confidence_by_tool", {}
        ) or {}
        mcp_tool = step.get("mcp_tool")
        if mcp_tool in tool_overrides:
            threshold = float(tool_overrides[mcp_tool])

        # Clamp threshold to sane range
        threshold = max(0.05, min(0.99, threshold))

        # Under constraints, removing whole-row exact duplicates is not held
        # back by the gate; row_removal still decides whether it may happen.
        exact_full_row = (
            self.enforcer is not None
            and mcp_tool in ("deduplicate", "remove_duplicates")
            and (step.get("params") or {}).get("method", "exact") == "exact"
            and not (step.get("params") or {}).get("subset"))

        if (not exact_full_row and isinstance(confidence, (int, float))
                and float(confidence) < threshold):
            run_state.skip_step(
                step_id,
                reason=f"Confidence gate: {float(confidence):.3f} < {threshold:.3f} (risk={risk_level})",
                code=SKIP_CONFIDENCE_GATE,
            )
            run_state.events.append({
                "type": "needs_review",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "step_id": step_id,
                "mcp_tool": mcp_tool,
                "confidence": float(confidence),
                "threshold": float(threshold),
                "risk_level": risk_level,
                "why": decision.get("why"),
                "suggestion": "Step skipped due to low confidence. Consider manual confirmation, stronger evidence, or adjust thresholds.",
            })
            return
        # --- end confidence gate ---

        if mcp_tool in RULE_TOOLS and not (self.enforcer and self.enforcer.rules):
            run_state.skip_step(step_id, reason="Not permitted: no unit-price rule",
                                code=SKIP_OTHER)
            return

        # --- Permissions (K6/K7): after dependencies and the confidence gate ---
        step_params = dict(step.get("params", {}))
        before_path = None
        if self.enforcer and mcp_tool in DATA_MUTATING_TOOLS:
            before_path = run_state.current_dataset_path
            narrowed = self.enforcer.narrow(step_id, mcp_tool, step_params, before_path)
            if narrowed is None:
                reason = self.enforcer.blocked[-1]["reason"]
                run_state.skip_step(step_id, reason=f"Not permitted: {reason}", code=SKIP_OTHER)
                self._permission_blocked.add(step_id)
                return
            step_params = narrowed

        run_state.start_step(step_id)
        version_before = run_state.current_dataset_path
        input_path = alignment = None

        try:
            # ---- Resolve inputs ----
            resolved_inputs = self._resolve_inputs(step, run_state)

            # ---- Execute MCP tool ----
            input_path = resolved_inputs.get("dataset_path")
            tool_params = step_params
            tool_params["version_label"] = _version_label(step, run_state)
            tool_params["run_dir"] = step.get("artifacts", {}).get(
                "run_dir", run_state.run_dir)  # ✅ 关键：把 run_dir 传给 client

            dprint("[executor] mcp_tool =", mcp_tool)

            if mcp_tool == "generate_report":

                stage2_run_dir = Path(run_state.run_dir)
                final_csv = run_state.current_dataset_path or ""

                tool_params.update({
                    "plan_id": (run_state.plan or {}).get("plan_id"),
                    "output_dataset_path": final_csv,

                    # stage1 profiling
                    "profiling_report_path": (
                        str(Path(run_state.initial_run_root) /
                            "stage1" / "reports" / "step_01_profile.json")
                        if hasattr(run_state, "initial_run_root") else None
                    ),

                    # stage2 reports
                    "metrics_report_path": str(stage2_run_dir / "reports" / "metrics.json"),
                    "validation_report_path": str(stage2_run_dir / "reports" / "validation_report.json"),
                    "patterns_report_path": str(stage2_run_dir / "reports" / "patterns.json"),

                    # diffs
                    "diff_paths": [str(p) for p in (stage2_run_dir / "diffs").glob("*.diff.json")],
                })

            result = self.mcp.call_tool(
                tool_name=mcp_tool,
                inputs=resolved_inputs,
                params=tool_params
            )
            if isinstance(result, dict):  # large; not for the run log
                alignment = result.pop("row_alignment", None)

            # ✅ NEW: merge extract_patterns → profile.issues.patterns
            if step["mcp_tool"] == "extract_patterns":
                patterns = result.get("detected_patterns", [])

                # run_state.profile 现在很可能是 {"profile": prof, "report_path": "..."}
                prof_container = run_state.profile or {}
                prof = prof_container.get("profile") if isinstance(
                    prof_container, dict) else None
                if isinstance(prof, dict):
                    prof.setdefault("issues_detected", [])
                    prof["issues_detected"].extend(patterns)

            # A mutating step that wrote no new version has failed (H3). Raise
            # before anything of its result is registered, diff included.
            if mcp_tool in DATA_MUTATING_TOOLS:
                self._require_new_version(mcp_tool, result, resolved_inputs)

            run_state.register_outputs(
                step_id=step["step_id"], outputs=result, promote_to_index=True)

            if step["mcp_tool"] in {"profile_dataset", "profiling"}:
                run_state.profile = result
                if isinstance(result, dict):
                    run_state.outputs_index.update(result)   # ✅ merge，不要覆盖
                dprint("[executor] run_state.profile set:",
                       bool(run_state.profile))

            # ---- Handle outputs ----
            self._handle_outputs(step, result, run_state)

            run_state.complete_step(step_id, result)

        except Exception as e:
            self._handle_step_error(step, e, run_state)

        if self.row_tracker and run_state.current_dataset_path != version_before:
            self.row_tracker.observe(mcp_tool, _version_label(step, run_state), input_path,
                                     run_state.current_dataset_path, alignment)

        # Outside the try: a violation fails the whole call, not just the step.
        if before_path and run_state.current_dataset_path != before_path:
            self.enforcer.observe(mcp_tool, before_path, run_state.current_dataset_path)

    # =========================
    # Input / Output Handling
    # =========================

    def _resolve_inputs(self, step: Dict[str, Any], run_state: RunState) -> Dict[str, Any]:
        """
        Resolve dataset_ref and prior outputs into concrete inputs
        """
        inputs = {}

        dataset_ref = step["inputs"]["dataset_ref"]  # executor 不直接懂 v0_raw
        inputs["dataset_path"] = run_state.resolve_dataset_path(
            dataset_ref)  # 它把 v0_raw 交给 run_state，run_state 负责把它变成真实文件路径

        inputs["run_dir"] = run_state.run_dir
        inputs["step_id"] = step["step_id"]

        # add any required prior outputs
        for req in step["inputs"].get("requires", []):
            inputs[req] = run_state.get_output(req)

        return inputs

    @staticmethod
    def _require_new_version(
        mcp_tool: str, result: Any, resolved_inputs: Dict[str, Any]
    ) -> None:
        path = result.get("output_dataset_path") if isinstance(result, dict) else None
        if not path or path == resolved_inputs["dataset_path"] or not os.path.isfile(path):
            raise RuntimeError(f"{mcp_tool} produced no new dataset version")

    def _handle_outputs(
        self,
        step: Dict[str, Any],
        result: Dict[str, Any],
        run_state: RunState
    ):
        """
        Register datasets, diffs, metrics, etc.
        """
        effects = step["effects"]

        if effects["produces_new_dataset_version"]:
            run_state.register_new_dataset(
                step_id=step["step_id"],
                dataset_path=result.get("output_dataset_path")
            )

        if effects["produces_diff"]:
            run_state.register_diff(
                step_id=step["step_id"],
                diff_path=result.get("diff_path")
            )

        run_state.register_outputs(step["step_id"], result)

        # 尝试从 tool result 里拿一个轻量 summary（工具没有就算了）
        run_state.register_change_summary(
            step_id=step["step_id"],
            summary=result.get("change_summary") if isinstance(
                result, dict) else None
        )

    # =========================
    # Error Handling & Rollback
    # =========================

    def _handle_step_error(
        self,
        step: Dict[str, Any],
        error: Exception,
        run_state: RunState
    ):
        step_id = step["step_id"]

        run_state.fail_step(
            step_id=step_id,
            error_type=type(error).__name__,
            message=str(error),
            stacktrace=traceback.format_exc()
        )

        on_fail = step["guards"].get("on_guard_fail", "halt")

        if on_fail == "rollback_and_halt":
            self._rollback(run_state)
            raise RuntimeError(f"Step {step_id} failed; rollback executed.")

        if on_fail == "continue_with_warning":
            return

        raise error

    def _rollback(self, run_state: RunState):
        """
        Roll back to last stable dataset
        """
        run_state.rollback_to_last_safe_version()

    # =========================
    # Utilities
    # =========================

    def _dependencies_satisfied(self, step: Dict[str, Any], run_state: RunState) -> bool:
        for dep in step.get("depends_on", []):
            # A step skipped for lack of permission does not hold back the
            # steps after it (K7); they run on the current version.
            if dep in self._permission_blocked:
                continue
            if not run_state.step_succeeded(dep):
                # If the dependency was non-blocking (continue_with_warning) and it
                # failed or was skipped, don't block the current step — it just means
                # the optional analysis didn't produce results, but cleaning can proceed.
                dep_step_def = next(
                    (s for s in (run_state.plan or {}).get("steps", [])
                     if s.get("step_id") == dep),
                    {}
                )
                dep_on_fail = dep_step_def.get("guards", {}).get("on_guard_fail", "halt")
                dep_status = run_state.steps.get(dep, {}).get("status")
                if dep_on_fail == "continue_with_warning" and dep_status in ("failed", "skipped"):
                    # Non-blocking dep failed/skipped → allow this step to proceed
                    continue
                return False
        return True
