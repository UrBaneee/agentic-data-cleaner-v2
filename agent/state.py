# agent/state.py

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid


def _utc_now_iso() -> str:
    # ❌ 旧方式（虽然还能用，但不推荐）
    # return datetime.utcnow().isoformat()
    # ✅ 新方式
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunState:
    # =========================
    # Run identity & meta
    # =========================
    run_id: str = field(default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}")
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    status: str = "initialized"  # initialized | running | completed | failed
    error: Optional[str] = None

    # Executor passes these in initialize(...)
    plan: Optional[Dict[str, Any]] = None
    intent: Optional[str] = None
    run_dir: Optional[str] = None

    # =========================
    # Data lineage
    # =========================
    initial_dataset_path: Optional[str] = None
    current_dataset_path: Optional[str] = None

    # dataset aliases -> concrete paths
    dataset_aliases: Dict[str, str] = field(default_factory=dict)

    # version history
    dataset_versions: List[Dict[str, Any]] = field(default_factory=list)
    # stack of dataset paths considered "safe"
    safe_versions_stack: List[str] = field(default_factory=list)

    profile: Optional[Dict[str, Any]] = None
    change_log: List[Dict[str, Any]] = field(default_factory=list)

    # =========================
    # Step lifecycle & logs
    # =========================
    current_step_id: Optional[str] = None
    steps: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    step_order: List[str] = field(default_factory=list)

    # =========================
    # Outputs & artifacts registry
    # =========================
    outputs_by_step: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    outputs_index: Dict[str, Any] = field(default_factory=dict)

    diffs: List[Dict[str, Any]] = field(default_factory=list)

    # misc events (rollback etc.)
    events: List[Dict[str, Any]] = field(default_factory=list)

    # ============================================================
    # Factory
    # ============================================================

    @classmethod
    def initialize(cls, **kwargs) -> "RunState":
        """
        Executor may pass arbitrary kwargs.
        We bind only fields RunState knows to keep API forward-compatible.
        """
        state = cls()

        for k, v in kwargs.items():
            if hasattr(state, k):
                setattr(state, k, v)

        # init dataset lineage
        if state.initial_dataset_path and not state.current_dataset_path:
            state.current_dataset_path = state.initial_dataset_path

        # Seed aliases for common refs (this is crucial for planner refs like "v0_raw")
        if state.initial_dataset_path:
            for alias in ["initial", "raw", "v0", "v0_raw"]:
                state.dataset_aliases[alias] = state.initial_dataset_path

            # Create version 0
            state.dataset_versions.append(
                {
                    "version": "v0",
                    "alias": "v0_raw",
                    "path": state.initial_dataset_path,
                    "created_at": _utc_now_iso(),
                    "step_id": None,
                }
            )
            state.safe_versions_stack.append(state.initial_dataset_path)

        # status is still initialized; executor will call mark_started()
        return state

    # ============================================================
    # Run lifecycle (executor expects these names)
    # ============================================================

    def mark_started(self):
        self.status = "running"
        self.started_at = self.started_at or _utc_now_iso()

    def mark_completed(self):
        self.status = "completed"
        self.completed_at = _utc_now_iso()

    def mark_failed(self, error: str):
        self.status = "failed"
        self.error = error
        self.completed_at = _utc_now_iso()

    def to_run_log(self) -> Dict[str, Any]:
        """
        Executor returns this as final run_log.
        Keep it JSON-serializable.
        """
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "error": self.error,
            "run_dir": self.run_dir,
            "intent": self.intent,
            "plan": self.plan,  # ok for MVP; later you can store only plan_id
            "initial_dataset_path": self.initial_dataset_path,
            "current_dataset_path": self.current_dataset_path,
            "dataset_versions": self.dataset_versions,
            "diffs": self.diffs,
            "change_log": self.change_log,
            "steps": [self.steps[sid] for sid in self.step_order],
            "events": self.events,
            "outputs_index": self.outputs_index,
            "profile": self.profile,
            "outputs_index_keys": sorted(list(self.outputs_index.keys())),
        }

    # ============================================================
    # Step lifecycle (executor expects these names)
    # ============================================================

    def start_step(self, step_id: str):
        self.current_step_id = step_id
        if step_id not in self.steps:
            self.steps[step_id] = {
                "step_id": step_id,
                "status": "running",  # running|succeeded|failed|skipped
                "started_at": _utc_now_iso(),
                "completed_at": None,
                "error": None,
                "meta": {},
            }
            self.step_order.append(step_id)
        else:
            # re-run or retry
            self.steps[step_id]["status"] = "running"
            self.steps[step_id]["started_at"] = _utc_now_iso()
            self.steps[step_id]["completed_at"] = None
            self.steps[step_id]["error"] = None

    def complete_step(self, step_id: str, result: Dict[str, Any]):
        rec = self.steps.setdefault(step_id, {"step_id": step_id, "meta": {}})
        rec["status"] = "succeeded"
        rec["completed_at"] = _utc_now_iso()
        rec["error"] = None
        # lightweight summary (avoid dumping huge payloads into run_log)
        rec["result_summary"] = {
            "keys": sorted(list(result.keys())) if isinstance(result, dict) else []
        }
        if step_id not in self.step_order:
            self.step_order.append(step_id)

        if self.current_step_id == step_id:
            self.current_step_id = None

    def skip_step(self, step_id: str, reason: str, code: str = "other"):
        rec = self.steps.setdefault(step_id, {"step_id": step_id, "meta": {}})
        rec["status"] = "skipped"
        rec["completed_at"] = _utc_now_iso()
        rec["error"] = None
        rec["skip_reason"] = reason
        rec["skip_code"] = code
        if step_id not in self.step_order:
            self.step_order.append(step_id)

    def fail_step(self, step_id: str, error: Exception | None = None, **kwargs):
        """
        Accepts structured error metadata (error_type/message/stacktrace/...) from executor.
        error is optional because executor may not pass an Exception object.
        """
        rec = self.steps.setdefault(step_id, {"step_id": step_id, "meta": {}})
        rec["status"] = "failed"
        rec["completed_at"] = _utc_now_iso()
        
        err_payload = {}
        if error is not None:
            err_payload["error"] = str(error)
        
        # executor-provided structured fields
        err_payload.update(kwargs)
        rec["error"] = err_payload

        if step_id not in self.step_order:
            self.step_order.append(step_id)

        if getattr(self, "current_step_id", None) == step_id:
            self.current_step_id = None
        
        self.status = "failed"
        # run-level error（优先用 message）
        self.error = err_payload.get("message") or err_payload.get("error")


    def step_succeeded(self, step_id: str) -> bool:
        return self.steps.get(step_id, {}).get("status") == "succeeded"

    # ============================================================
    # Input resolution (executor expects these names)
    # ============================================================

    def resolve_dataset_path(self, dataset_ref: str) -> str:
        """
        Resolve dataset_ref -> concrete dataset_path.
        Supports:
          - "initial", "v0_raw", "raw"
          - "current"
          - any previously registered alias
          - fallback: treat dataset_ref as already a path
        """
        if not dataset_ref:
            raise ValueError("dataset_ref is empty")

        # common refs
        if dataset_ref in ("current", "latest"):
            if not self.current_dataset_path:
                raise FileNotFoundError("current_dataset_path is not set")
            return self.current_dataset_path

        if dataset_ref in self.dataset_aliases:
            return self.dataset_aliases[dataset_ref]

        if dataset_ref in ("initial", "raw", "v0", "v0_raw"):
            if not self.initial_dataset_path:
                raise FileNotFoundError("initial_dataset_path is not set")
            return self.initial_dataset_path

        # fallback: assume it's a concrete path
        return dataset_ref

    def get_output(self, key: str) -> Any:
        """
        Executor uses this for step inputs 'requires'.
        """
        if key in self.outputs_index:
            return self.outputs_index[key]

        raise KeyError(
            f"Required output '{key}' not found in outputs_index. "
            f"Known keys: {sorted(list(self.outputs_index.keys()))}"
        )

    # ============================================================
    # Output / artifact registration (executor expects these names)
    # ============================================================

    def register_outputs(
        self,
        step_id: str,
        # 兼容旧调用：register_outputs(step_id, result=...)
        result: Optional[Dict[str, Any]] = None,
        # 兼容新调用：register_outputs(step_id, outputs=...)
        outputs: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> None:
        """
        Register tool outputs for a step.
        Compatible with both:
          - register_outputs(step_id=..., outputs=...)
          - register_outputs(step_id=..., result=...)
          """
        if outputs is None:
            outputs = result
        if outputs is None:
            outputs = {}

        # 1) per-step outputs
        self.outputs_by_step[step_id] = outputs
        # 2) global flat index (方便后续 two-stage 直接拿 profiling_report)
        for k, v in outputs.items():
            self.outputs_index[k] = v

    def register_new_dataset(self, step_id: str, dataset_path: Optional[str]):
        """
        Called when a step produces a new dataset version.
        Updates current_dataset_path and pushes a safe version.
        """
        if not dataset_path:
            # do not crash; keep previous current dataset
            self.events.append(
                {
                    "type": "warn",
                    "timestamp": _utc_now_iso(),
                    "message": f"register_new_dataset called but dataset_path is empty (step={step_id})",
                }
            )
            return

        self.current_dataset_path = dataset_path

        # assign a new version id
        version_id = f"v{len(self.dataset_versions)}"
        alias = version_id
        self.dataset_versions.append(
            {
                "version": version_id,
                "alias": alias,
                "path": dataset_path,
                "created_at": _utc_now_iso(),
                "step_id": step_id,
            }
        )

        # allow future steps to reference by alias (v1, v2, ...)
        self.dataset_aliases[alias] = dataset_path

        # mark as safe once produced by a successful step
        self.safe_versions_stack.append(dataset_path)

    def register_diff(self, step_id: str, diff_path: Optional[str]):
        if not diff_path:
            return
        self.diffs.append(
            {
                "step_id": step_id,
                "diff_path": diff_path,
                "created_at": _utc_now_iso(),
            }
        )

    def register_change_summary(self, step_id: str, summary: Dict[str, Any] | None):
        if not summary:
            return
        self.change_log.append({
            "step_id": step_id,
            "created_at": _utc_now_iso(),
            **summary,
        })

    # ============================================================
    # Rollback (executor expects these names)
    # ============================================================

    def rollback_to_last_safe_version(self):
        """
        Roll back to last known safe dataset path.
        """
        if not self.safe_versions_stack:
            raise RuntimeError(
                "No safe dataset versions available to rollback to.")

        last_safe = self.safe_versions_stack[-1]
        self.current_dataset_path = last_safe

        self.events.append(
            {
                "type": "rollback",
                "timestamp": _utc_now_iso(),
                "restored_dataset_path": last_safe,
            }
        )
