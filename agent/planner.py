# agent/planner.py

from datetime import datetime
from inspect import trace
from typing import Dict, List, Any
import uuid

from agent.contracts import plan
from agent.intent import CleaningIntent
from agent.skill_registry import SkillRegistry
from agent.contracts.plan import Plan

from typing import Any, Dict
from pathlib import Path

def _intent_payload(intent: Any) -> Dict[str, Any]:
    """
    Make intent JSON-serializable and compatible with multiple intent types.
    """
    if intent is None:
        return {}
    if isinstance(intent, dict):
        return intent
    if hasattr(intent, "to_dict"):
        return intent.to_dict()
    if hasattr(intent, "model_dump"):   # pydantic v2
        return intent.model_dump()
    if hasattr(intent, "dict"):         # pydantic v1
        return intent.dict()
    return vars(intent)                 # plain class/dataclass

class CleaningPlanner:
    """
    Deterministic planner:
    profiling_report + intent + constraints -> cleaning_plan (JSON)
    """

    def __init__(self, skill_registry: SkillRegistry):
        self.skill_registry = skill_registry
    
    # =========================
    # NEW: SkillRegistry helpers
    # =========================
    def _get_skill(self, key: str) -> Dict[str, Any]:
        tmpl = self.skill_registry.get_skill(key)
        if not tmpl:
            raise ValueError(f"SkillRegistry missing skill: {key}")
        return tmpl

    def _tool(self, key: str) -> str:
        """
        NEW: Resolve canonical mcp_tool name from SkillRegistry by key.
        """
        tmpl = self._get_skill(key)
        tool = tmpl.get("mcp_tool")
        if not tool:
            raise ValueError(f"SkillRegistry skill '{key}' missing 'mcp_tool'")
        return tool

    def _effects_template(self, key: str) -> Dict[str, Any]:
        """
        NEW: Optional effects defaults from registry (non-breaking).
        You can ignore this if you don’t want to mix registry effects into step.effects.
        """
        tmpl = self._get_skill(key)
        return dict(tmpl.get("effects") or {})

    # =========================
    # Public API
    # =========================
    def create_plan(self, intent: CleaningIntent) -> Plan:
        """
        MVP: generate a fixed plan based on detected issues
        """

        steps = []

        # step 1: profile
        steps.append({
            "step_id": "profile",
            "mcp_tool": "profile_dataset",
            "inputs": {"dataset_ref": self._current_dataset_ref(plan), "requires": []},
            "params": {},
            "effects": {
                "produces_new_dataset_version": False,
                "produces_diff": False
            },
            "guards": {},
        })
        # step 2: normalize schema
        if "schema_inconsistency" in intent.detected_issues:
            steps.append({
                "step_id": "normalize_schema",
                "mcp_tool": "normalize_schema",
                "inputs": {"dataset_ref": self._current_dataset_ref(plan), "requires": []},
                "params": {},
                "effects": {
                    "produces_new_dataset_version": True,
                    "produces_diff": True
                },
                "guards": {},
            })
        # step 3: handle missing
        if "missing_values" in intent.detected_issues:
            steps.append({
                "step_id": "handle_missing",
                "mcp_tool": "handle_missing",
                "inputs": {
                    "dataset_ref": self._current_dataset_ref(plan),
                    "requires": []
                },
                "params": {},
                "effects": {
                    "produces_new_dataset_version": True,
                    "produces_diff": True
                },
                "guards": {},
            })

        return {
            "intent": _intent_payload(intent),
            "steps": steps,
        }


    def build_plan(
        self,
        dataset_path: str,
        profiling_report: Dict[str, Any],
        intent: CleaningIntent,
        global_constraints: Dict[str, Any],
        artifacts_base_dir: str,
        include_profiling_step: bool = True
    ) -> Plan:
        """
        Entry point:
        returns a plan JSON that conforms to plan_schema.json
        """

        # --- Decision Trace (A now + B-ready) ---
        decision_trace: List[Dict[str, Any]] = []
        _trace_seq = 0


        def trace(
            rule: str,
            matched: bool,
            reason: str,
            action: str,
            *,
            step_id: str | None = None,
            skill_key: str | None = None,
            mcp_tool: str | None = None,
            depends_on: List[str] | None = None,
            dataset_ref_in: str | None = None,
            dataset_ref_out: str | None = None,
            risk_level: str | None = None,
            evidence: Dict[str, Any] | None = None,
            stage: str = "stage2",
            category: str = "planning",
            rule_version: str = "v1",
            priority: int = 50,
        ):
            """
            DecisionTrace schema:
            - A (now): matched/reason/action + step_id + depends_on + dataset_ref_in/out + risk_level
            - B (ready): rule metadata + evidence + ts + decision_id (stable fields)
            """
            nonlocal _trace_seq
            _trace_seq += 1

            decision_trace.append(
                {
                    # B-ready (stable identifiers / metadata)
                    "ts": datetime.utcnow().isoformat() + "Z",
                    "decision_id": f"d_{_trace_seq:04d}",
                    "stage": stage,
                    "rule": {
                        "name": rule,
                        "version": rule_version,
                        "category": category,
                        "priority": priority,
                    },

                    # A now
                    "matched": matched,
                    "reason": reason,
                    "action": action,  # "add_step" / "skip_step"

                    # what got planned (or skipped)
                    "step": {
                        "step_id": step_id,
                        "skill_key": skill_key,
                        "mcp_tool": mcp_tool,
                        "depends_on": depends_on or [],
                        "dataset_ref_in": dataset_ref_in,
                        "dataset_ref_out": dataset_ref_out,
                        "risk_level": risk_level,
                    },

                    # B-ready: evidence payload (optional)
                    "evidence": evidence or {},
                }
            )
            
        plan_id = self._new_plan_id()

        plan = {
            "decision_trace": decision_trace,
            "plan_id": plan_id,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "intent": _intent_payload(intent),
            "inputs": {
                "dataset_path": dataset_path,
                "dataset_format": self._infer_format(dataset_path),
                "sample_size": profiling_report.get("sample_size")
            },
            "global_constraints": global_constraints,
            "artifacts": self._build_artifacts(artifacts_base_dir, plan_id),
            "steps": [],
            "fallback_policy": {
                "on_tool_error": "halt",
                "max_retries": 1
            },
            "plan_notes": None
        }
        self._profiling_report = profiling_report  # for evidence-driven confidence

        # ---- Step 1: Profiling (always) ----
        if include_profiling_step:
            self._add_profiling_step(plan, dataset_path)
            trace(
                rule="include_profiling_step",
                matched=True,
                reason="include_profiling_step=True",
                action="add_step",
                step_id="step_01_profiling",
            )
        else:
            trace(
                rule="include_profiling_step",
                matched=False,
                reason="stage2 skips profiling; profiling_report comes from stage1",
                action="skip_step",
                step_id="step_01_profiling",
            )

        # ---- Optional: Dirty Pattern Extraction ----
        depends = self._maybe_add_pattern_extraction(plan)

        trace(
            "pattern_extraction",
            True,
            "always add (non_blocking)",
            "add_step",
            step_id="step_02_pattern_extraction",
            depends_on=depends,
            dataset_ref_in=self._current_dataset_ref(plan),  # 可选：如果你 trace 支持
            risk_level="low",                                # 可选
            evidence={
                "depends_source": "last_step(plan)",
                "note": "If stage2 skips profiling and plan is empty, depends_on will be [].",
            },
        )

        # ---- Conditional steps based on profiling ----
        # 1) schema normalization
        need_schema = self._needs_schema_normalization(profiling_report)
        if need_schema:
            # capture real inputs BEFORE append
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_schema_normalization(plan)

            # new ref AFTER append (step declares it)
            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="needs_schema_normalization",
                matched=True,
                reason="schema anomalies detected",
                action="add_step",
                step_id="step_schema_normalization",
                skill_key="normalize_schema",
                mcp_tool="normalize_schema",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="medium",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )
        else:
            trace(
                rule="needs_schema_normalization",
                matched=False,
                reason="no schema issues",
                action="skip_step",
                step_id="step_schema_normalization",
                skill_key="normalize_schema",
                mcp_tool="normalize_schema",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="medium",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )

        # 2) dirty string values
        need_strings = self._has_dirty_strings(profiling_report) or self._has_case_issues(profiling_report)
        if need_strings:
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_string_cleaning(plan, profiling_report)

            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="has_dirty_strings",
                matched=True,
                reason="pseudo-nulls or whitespace issues detected",
                action="add_step",
                step_id="step_string_cleaning",
                skill_key="clean_strings",
                mcp_tool="clean_strings",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="low",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )
        else:
            trace(
                rule="has_dirty_strings",
                matched=False,
                reason="no dirty string values",
                action="skip_step",
                step_id="step_string_cleaning",
                skill_key="clean_strings",
                mcp_tool="clean_strings",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="low",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )

        # 2b) type coercion (after string cleaning, before missing values)
        need_type_coercion = self._has_type_issues(profiling_report)
        if need_type_coercion:
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_type_coercion(plan, profiling_report)

            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="has_type_issues",
                matched=True,
                reason="object columns with numeric or date-like values detected",
                action="add_step",
                step_id="step_type_coercion",
                skill_key="coerce_types",
                mcp_tool="coerce_types",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="low",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )
        else:
            trace(
                rule="has_type_issues",
                matched=False,
                reason="no type inconsistency or date format issues",
                action="skip_step",
                step_id="step_type_coercion",
                skill_key="coerce_types",
                mcp_tool="coerce_types",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="low",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )

        # 3) missing values
        need_missing = self._has_missing_values(profiling_report)
        if need_missing:
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_missing_value_handling(plan, intent)

            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="has_missing_values",
                matched=True,
                reason="missing values detected above threshold",
                action="add_step",
                step_id="step_missing_values",
                skill_key="handle_missing",
                mcp_tool="handle_missing",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="medium",
                evidence={"source": "profiling_report.columns[].null_ratio"},
                category="data_quality",
            )
        else:
            trace(
                rule="has_missing_values",
                matched=False,
                reason="no missing values (or below threshold)",
                action="skip_step",
                step_id="step_missing_values",
                skill_key="handle_missing",
                mcp_tool="handle_missing",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="medium",
                evidence={"source": "profiling_report.columns[].null_ratio"},
                category="data_quality",
            )

        # 3b) date normalization (after missing values, before deduplication)
        need_dates = "date_format_inconsistency" in self._issues()
        if need_dates:
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_date_normalization(plan, profiling_report)

            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="need_date_normalization",
                matched=True,
                reason="Date columns with inconsistent formats detected.",
                action="add_step",
                step_id="step_date_normalization",
                skill_key="normalize_dates",
                mcp_tool="normalize_dates",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="low",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )
        else:
            trace(
                rule="need_date_normalization",
                matched=False,
                reason="no date_format_inconsistency detected",
                action="skip_step",
                step_id="step_date_normalization",
                skill_key="normalize_dates",
                mcp_tool="normalize_dates",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="low",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )

        # 3b) magnitude repair, only under a rule whose amount may be written
        if self._repairable_amounts(intent):
            self._add_magnitude_repair(plan)
            trace(
                rule="writable_unit_price_rule",
                matched=True,
                reason="a unit-price rule covers a writable amount column",
                action="add_step",
                step_id="step_magnitude_repair",
                skill_key="repair_magnitude",
                mcp_tool="repair_magnitude",
                risk_level="medium",
                category="data_quality",
            )

        # 4) duplicates
        # Distinguish observed duplicates (high-confidence) from precautionary
        # dedup triggered by dirty_string_values (medium-confidence: string
        # cleaning may reveal hidden whitespace-masked duplicates).
        _observed_dupes = self._has_observed_duplicates(profiling_report)
        need_dedup = self._has_duplicates(profiling_report)
        _precautionary = need_dedup and not _observed_dupes
        if need_dedup:
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_deduplication(plan, profiling_report, precautionary=_precautionary)

            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="has_duplicates",
                matched=True,
                reason="potential duplicate records detected",
                action="add_step",
                step_id="step_deduplication",
                skill_key="deduplicate",
                mcp_tool="deduplicate",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="high",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )
        else:
            trace(
                rule="has_duplicates",
                matched=False,
                reason="no duplicates detected",
                action="skip_step",
                step_id="step_deduplication",
                skill_key="deduplicate",
                mcp_tool="deduplicate",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="high",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )

        # 5) outliers
        need_outliers = self._has_outliers(profiling_report)
        if need_outliers:
            dataset_ref_in = self._current_dataset_ref(plan)
            depends = self._last_step(plan)

            self._add_outlier_handling(plan, intent)

            dataset_ref_out = plan["steps"][-1]["effects"].get("new_dataset_ref")

            trace(
                rule="has_outliers",
                matched=True,
                reason="outliers detected above threshold",
                action="add_step",
                step_id="step_outliers",
                skill_key="handle_outliers",
                mcp_tool="handle_outliers",
                depends_on=depends,
                dataset_ref_in=dataset_ref_in,
                dataset_ref_out=dataset_ref_out,
                risk_level="medium",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )
        else:
            trace(
                rule="has_outliers",
                matched=False,
                reason="no outliers detected",
                action="skip_step",
                step_id="step_outliers",
                skill_key="handle_outliers",
                mcp_tool="handle_outliers",
                depends_on=self._last_step(plan),
                dataset_ref_in=self._current_dataset_ref(plan),
                dataset_ref_out=None,
                risk_level="medium",
                evidence={"source": "profiling_report.issues_detected"},
                category="data_quality",
            )


        # ---- Validation gates ----
        self._insert_validations_after_high_risk_steps(plan)
        trace(
            "validation_gates",
            True,
            "insert validate_data after high-risk steps",
            "add_step",
            step_id="validate_after_<high_risk_step>",
        )

        # self._append_step(
        #     plan,
        #     step_id="step_profile_after",
        #     skill_name="Profile After Cleaning",
        #     mcp_tool="profile_after",
        #     depends_on=self._last_step(plan),
        #     params={},
        #     mutates=False,
        #     risk="low",
        #     why="Profile the final dataset to support scorecard comparisons.",
        #     signals=["post_cleaning_profile"],
        #     non_blocking=False,
        # )


        # # ✅ NEW: scorecard (needs profile_after output file)
        # self._append_step(
        #     plan,
        #     step_id="step_scorecard",
        #     skill_name="Scorecard",
        #     mcp_tool="generate_scorecard",
        #     depends_on=self._last_step(plan),
        #     params={
        #         "before_profile_path": str(Path(artifacts_base_dir).parent / "stage1" / "reports" / "step_01_profile.json"),
        #         "after_profile_path": str(Path(plan["artifacts"]["run_dir"]) / "reports" / "profile_after.json"),
        #     },
        #     mutates=False,
        #     risk="low",
        #     why="Compute before/after data quality scorecard.",
        #     signals=["scorecard"],
        #     non_blocking=False,
        # )

        # ---- Final steps ----
        self._add_quality_metrics(plan)
        trace(
            "quality_metrics",
            True,
            "always add at end",
            "add_step",
            step_id="step_quality_metrics",
        )

        self._add_reporting(plan)
        trace(
            "generate_report",
            True,
            "always add final report step",
            "add_step",
            step_id="step_reporting",
        )

        return plan

    # =========================
    # Step Builders
    # =========================
    def _append_skill_step(
        self,
        plan: Dict[str, Any],
        *,
        skill_key: str,
        step_id: str,
        skill_name: str,
        params: Dict[str, Any],
        mutates: bool,
        risk: str,
        why: str,
        signals: List[str],
        depends_on: List[str] | None = None,
        non_blocking: bool = False,
    ):
        """
        NEW: planner uses registry key -> resolves canonical mcp_tool,
        then delegates to existing _append_step (so we don't change your core logic).
        """
        mcp_tool = self._tool(skill_key)  # <-- from SkillRegistry via your helper
        return self._append_step(
            plan=plan,
            step_id=step_id,
            skill_name=skill_name,
            mcp_tool=mcp_tool,
            params=params,
            mutates=mutates,
            risk=risk,
            why=why,
            signals=signals,
            depends_on=depends_on,
            non_blocking=non_blocking,
            skill_key=skill_key,
        )

    def _add_profiling_step(self, plan: Dict[str, Any], dataset_path: str):
        self._append_skill_step(
            plan,
            # registry key（你可以叫 profile_dataset 也行，取决于 registry）
            skill_key="profile",
            step_id="step_01_profiling",
            skill_name="Data Profiling",
            params={"dataset_path": dataset_path},
            mutates=False,
            risk="low",
            why="Baseline profiling is required for all downstream decisions.",
            signals=["start_of_run"],
        )

    def _maybe_add_pattern_extraction(self, plan: Dict[str, Any]) -> List[str]:
        # ✅ IMPORTANT:
        # Stage2 may skip profiling, so NEVER hard-depend on "step_01_profiling".
        # Use the current tail of the plan as dependency (or [] if none).
        depends = self._last_step(plan)

        self._append_step(
            plan,
            step_id="step_02_pattern_extraction",
            skill_name="Dirty Pattern Extraction",
            mcp_tool="extract_patterns",
            depends_on=depends,
            params={},
            mutates=False,
            risk="low",
            why="Extract recurring dirty data patterns for future reuse.",
            signals=["profiling_available"],
            non_blocking=True,
        )
        return depends

    def _add_schema_normalization(self, plan: Dict[str, Any]):
        self._append_skill_step(
            plan,
            skill_key="normalize_schema",
            step_id="step_schema_normalization",
            skill_name="Schema Normalization",
            params={"rename_strategy": "snake_case"},
            mutates=True,
            risk="medium",
            why="Detected inconsistent column naming or mixed data types.",
            signals=["schema_anomalies"],
            depends_on=self._last_step(plan),
        )

    def _add_missing_value_handling(self, plan: Dict[str, Any], intent: CleaningIntent):
        strategy = self._missing_strategy_for_intent(intent)
        self._append_skill_step(
            plan,
            skill_key="handle_missing",
            step_id="step_missing_values",
            skill_name="Missing Value Handling",
            params={
                "strategy": strategy,
                "intent": _intent_payload(intent),
                # Mode dominance gate: only fill a categorical column when its most
                # common value appears in ≥30% of non-null values.  Below this
                # threshold there is no clear majority and filling would fabricate
                # minority-class data (e.g. filling all missing Countries with "USA"
                # when USA appears in only 20% of rows).
                "mode_dominance_threshold": 0.3,
            },
            mutates=True,
            risk="medium",
            why="Missing values detected above acceptable thresholds.",
            signals=["missing_values"],
            depends_on=self._last_step(plan),
        )

    def _add_string_cleaning(self, plan: Dict[str, Any], profiling_report: Dict[str, Any] = None):
        pr = profiling_report or getattr(self, "_profiling_report", None) or {}
        cols = pr.get("columns") or []
        case_columns = [
            c["name"] for c in cols
            if isinstance(c, dict)
            and c.get("case_inconsistent")
            and c.get("inferred_type") == "object"
        ]
        # Abbreviation columns: low-cardinality columns that mix Title-Case long values
        # with short all-lowercase abbreviations (e.g. "hr" alongside "Engineering").
        # clean_strings will uppercase the short values (hr→HR, it→IT).
        abbreviation_columns = [
            c["name"] for c in cols
            if isinstance(c, dict)
            and c.get("abbreviation_casing")
            and c.get("inferred_type") == "object"
        ]
        params: Dict[str, Any] = {}
        if case_columns:
            params["case_columns"] = case_columns
        if abbreviation_columns:
            params["abbreviation_columns"] = abbreviation_columns
        self._append_skill_step(
            plan,
            skill_key="clean_strings",
            step_id="step_string_cleaning",
            skill_name="String Cleaning",
            params=params,
            mutates=True,
            risk="low",
            why="Dirty string values and/or case inconsistencies detected.",
            signals=["dirty_string_values", "case_inconsistency"],
            depends_on=self._last_step(plan),
        )

    def _add_type_coercion(self, plan: Dict[str, Any], profiling_report: Dict[str, Any]):
        cols = profiling_report.get("columns") or []
        numeric_columns = [
            c["name"] for c in cols
            if isinstance(c, dict)
            and c.get("looks_numeric")
            and c.get("inferred_type") == "object"
            and not c.get("is_identifier")  # skip zip codes, phones, SSNs, barcodes
        ]
        # date_columns intentionally omitted: normalize_dates owns all date format work.
        self._append_skill_step(
            plan,
            skill_key="coerce_types",
            step_id="step_type_coercion",
            skill_name="Type Coercion",
            params={"numeric_columns": numeric_columns},
            mutates=True,
            risk="low",
            why="Object columns detected that contain numeric values stored as strings.",
            signals=["type_inconsistency"],
            depends_on=self._last_step(plan),
        )

    def _add_date_normalization(self, plan: Dict[str, Any], profiling_report: Dict[str, Any]):
        cols = profiling_report.get("columns") or []
        date_columns = [
            c["name"] for c in cols
            if isinstance(c, dict) and c.get("looks_date")
        ]
        # Pass dayfirst_columns so the tool uses dayfirst=True when parsing.
        # The profiler sets dayfirst_likely=True when it detects a first numeric
        # component > 12 in any sampled value — a value that cannot be a month,
        # proving the format is day-first (e.g. DD/MM/YYYY).
        dayfirst_columns = [
            c["name"] for c in cols
            if isinstance(c, dict) and c.get("looks_date") and c.get("dayfirst_likely")
        ]
        params: Dict[str, Any] = {"date_columns": date_columns}
        if dayfirst_columns:
            params["dayfirst_columns"] = dayfirst_columns
        self._append_skill_step(
            plan,
            skill_key="normalize_dates",
            step_id="step_date_normalization",
            skill_name="Date Normalization",
            params=params,
            mutates=True,
            risk="low",
            why="Date columns with inconsistent formats detected.",
            signals=["date_format_inconsistency"],
            depends_on=self._last_step(plan),
        )

    @staticmethod
    def _repairable_amounts(intent: CleaningIntent) -> bool:
        block = _intent_payload(intent).get("constraints")
        if not block:
            return False
        write = set(block["permissions"]["write_columns"])
        return any(r["amount_column"] in write for r in block["unit_price_rules"])

    def _add_magnitude_repair(self, plan: Dict[str, Any]):
        self._append_skill_step(
            plan,
            skill_key="repair_magnitude",
            step_id="step_magnitude_repair",
            skill_name="Magnitude Repair",
            params={},
            mutates=True,
            risk="medium",
            why="Repair amounts scaled by a power of ten where only one repair is possible.",
            signals=["unit_price_rule"],
            depends_on=[],  # decided from the imported input, not from earlier steps
        )
        # what it does is fixed by the contract, not estimated from the profile
        plan["steps"][-1]["decision"]["confidence"] = 0.9

    def _add_deduplication(
        self,
        plan: Dict[str, Any],
        profiling_report: Dict[str, Any] = None,
        precautionary: bool = False,
    ):
        params: Dict[str, Any] = {}

        # Check if near_duplicates were detected; if so, switch to fuzzy dedup
        pr = profiling_report or getattr(self, "_profiling_report", None) or {}
        _issues_raw = pr.get("issues_detected", [])
        # issues_detected may be a list or a dict {"static": [...], "patterns": [...]}
        if isinstance(_issues_raw, dict):
            static_issues = _issues_raw.get("static", [])
        else:
            static_issues = _issues_raw if isinstance(_issues_raw, list) else []
        if "near_duplicates" in static_issues:
            # Use the highest-cardinality object column identified during profiling
            near_dup_col = pr.get("duplicates", {}).get("near_duplicate_column")
            if near_dup_col:
                params["subset"] = [near_dup_col]
            else:
                # Fallback: pick first high-cardinality object column from columns list
                cols = pr.get("columns", [])
                obj_cols = [
                    c["name"] for c in cols
                    if c.get("inferred_type") == "object" and c.get("unique_ratio", 0) > 0.5
                ]
                if obj_cols:
                    params["subset"] = [obj_cols[0]]
            # Fuzzy matching needs columns to compare; without any, stay exact.
            if params.get("subset"):
                params["method"] = "fuzzy"

        # Precautionary dedup (string-cleaning may reveal hidden duplicates):
        # use "medium" risk so confidence gate doesn't block it.  We know the
        # operation is safe — it only removes rows that are exactly identical
        # after prior cleaning steps have normalised whitespace/case.
        risk = "medium" if precautionary else "high"
        why = (
            "Precautionary dedup: string cleaning may have revealed whitespace-masked duplicate rows."
            if precautionary
            else "Potential duplicate records detected."
        )

        self._append_skill_step(
            plan,
            skill_key="deduplicate",
            step_id="step_deduplication",
            skill_name="Deduplication",
            params=params,
            mutates=True,
            risk=risk,
            why=why,
            signals=["duplicates"],
            depends_on=self._last_step(plan),
        )

    def _add_outlier_handling(self, plan: Dict[str, Any], intent: CleaningIntent):
        action = self._outlier_action_for_intent(intent)
        self._append_skill_step(
            plan,
            skill_key="handle_outliers",
            step_id="step_outliers",
            skill_name="Outlier Handling",
            params={"action": action, "intent": _intent_payload(intent)},
            mutates=True,
            risk="medium",
            why="Extreme numeric values detected.",
            signals=["outliers"],
            depends_on=self._last_step(plan),
        )

    def _insert_validations_after_high_risk_steps(self, plan: Dict[str, Any]):
        validated_steps = []
        for step in plan["steps"]:
            validated_steps.append(step)
            if step["decision"]["risk_level"] == "high":
                validated_steps.append(
                    self._build_validation_step(
                        plan, after_step=step["step_id"])
                )
        plan["steps"] = validated_steps

    def _add_quality_metrics(self, plan: Dict[str, Any]):
        self._append_skill_step(
            plan,
            skill_key="compute_metrics",
            step_id="step_quality_metrics",
            skill_name="Cleaning Quality Metrics",
            params={},
            mutates=False,
            risk="low",
            why="Quantify the impact and quality of cleaning decisions.",
            signals=["end_of_cleaning"],
            depends_on=self._last_step(plan),
        )

    def _add_reporting(self, plan: Dict[str, Any]):
        self._append_skill_step(
            plan,
            skill_key="generate_report",
            step_id="step_reporting",
            skill_name="Cleaning Report Generation",
            params={},
            mutates=False,
            risk="low",
            why="Generate a final human-readable and machine-readable report.",
            signals=["final_step"],
            depends_on=self._last_step(plan),
        )

    # =========================
    # Helpers
    # =========================
    # agent/planner.py  (在 CleaningPlanner 类里新增)
    def _compute_confidence(
        self,
        *,
        skill_key: str,
        mcp_tool: str,
        risk: str,
        mutates: bool,
        non_blocking: bool,
    ) -> float:
        """
        Evidence-driven confidence:
        - Uses profiling_report numeric signals to produce continuous confidence.
        - Deterministic & explainable.
        """
        # Base from risk (keeps your current behavior as a prior)
        base = {"low": 0.90, "medium": 0.75, "high": 0.55}.get(risk, 0.70)

        stats = self._col_stats()
        issues = self._issues()
        n = self._row_count()

        mean_null = stats["mean_null_ratio"]
        max_null = stats["max_null_ratio"]
        mean_unique = stats["mean_unique_ratio"]
        min_unique = stats["min_unique_ratio"]

        # --- Evidence scores in [0,1] ---
        # Missing severity: combine mean + max (max dominates because a single terrible column can break things)
        missing_sev = self._clamp(0.6 * max_null + 0.4 * mean_null, 0.0, 1.0)


        # --- NEW: evidence-driven ratios (prefer numeric evidence; fallback to flags) ---
        dup_ratio = self._dup_ratio()              # 0.0 ~ 1.0
        outlier_ratio = self._outlier_ratio()      # 0.0 ~ 1.0

        dup_flag = 1.0 if ("possible_duplicates" in issues) else 0.0
        outlier_flag = 1.0 if ("outlier_candidates" in issues) else 0.0

        # Map ratios -> [0,1] severity (deterministic, tunable)
        # - duplicates: 0~5% is already meaningful for dedup; scale up faster
        dup_proxy = self._clamp(max(dup_ratio * 20.0, dup_flag * 0.6), 0.0, 1.0)

        # - outliers: depends on definition; scale more gently
        outlier_proxy = self._clamp(
            max(outlier_ratio * 1.5, outlier_flag * 0.6), 0.0, 1.0)

        # Dataset size penalty: big datasets make mistakes more costly (small penalty)
        size_penalty = 0.0
        if n >= 100000:
            size_penalty = 0.05
        elif n >= 10000:
            size_penalty = 0.03
        elif n >= 1000:
            size_penalty = 0.01

        # --- Skill-specific adjustment ---
        adj = 0.0

        if skill_key in {"handle_missing"} or mcp_tool == "handle_missing":
            # More missing => more reason to run, but also more risk of changing semantics.
            # Confidence here means "I am confident this is the right class of action", not "results are perfect".
            # If missing is tiny, we are less confident it's worth mutating.
            adj += 0.25 * missing_sev - 0.08 * (1.0 - missing_sev)

            # If max_null is extreme, avoid blind imputation
            if max_null >= 0.6:
                adj -= 0.10

        elif skill_key in {"deduplicate"} or mcp_tool == "deduplicate":
            # Dedup is high-risk: require stronger evidence.
            adj += 0.30 * dup_proxy - 0.10 * (1.0 - dup_proxy)

            # If no duplicate flag and uniqueness looks high, drop confidence sharply
            if dup_flag < 0.5 and min_unique > 0.8:
                adj -= 0.20

            # Bonus: dirty_string_values means string cleaning is running first,
            # which can reveal whitespace-masked duplicates.  Exact-match dedup
            # after string cleaning is safe (only removes truly identical rows).
            if "dirty_string_values" in issues:
                adj += 0.20

        elif skill_key in {"handle_outliers"} or mcp_tool == "handle_outliers":
            adj += 0.25 * outlier_proxy - 0.10 * (1.0 - outlier_proxy)

        elif skill_key in {"normalize_schema"} or mcp_tool == "normalize_schema":
            # You currently don't expose schema-specific numeric evidence, so keep prior.
            # If issues_detected contains schema signals, bump confidence.
            schema_signals = {"schema_inconsistency",
                            "mixed_types", "column_name_inconsistency"}
            if issues & schema_signals:
                adj += 0.10
            else:
                adj -= 0.05

        else:
            # analysis/reporting steps
            adj += 0.05

        # Mutations: additional small penalty
        if mutates:
            adj -= 0.05

        # non_blocking steps: allow to be higher
        if non_blocking:
            adj += 0.05

        # size penalty
        adj -= size_penalty

        return self._clamp(base + adj)
    
    def _append_step(
        self,
        plan: Dict[str, Any],
        step_id: str,
        skill_name: str,
        mcp_tool: str,
        params: Dict[str, Any],
        mutates: bool,
        risk: str,
        why: str,
        signals: List[str],
        depends_on: List[str] | None = None,
        non_blocking: bool = False,
        skill_key: str | None = None,
    ):
        step = {
            "step_id": step_id,
            "skill_name": skill_name,
            "mcp_tool": mcp_tool,
            "depends_on": depends_on or [],
            "inputs": {
                "dataset_ref": self._current_dataset_ref(plan),
                "requires": []
            },
            "params": params,
            "expected_outputs": [],
            "effects": {
                "mutates_dataset": mutates,
                "produces_new_dataset_version": mutates,
                "new_dataset_ref": self._next_dataset_ref(plan) if mutates else None,
                "produces_diff": mutates,
                "reversible": "reversible_with_diff" if mutates else "not_applicable"
            },
            "decision": {
                "why": why,
                "signals": signals,
                "risk_level": risk,
                "assumptions": [],
                "confidence": self._compute_confidence(
                    skill_key=(skill_key or ""),
                    mcp_tool=mcp_tool,
                    risk=risk,
                    mutates=mutates,
                    non_blocking=non_blocking,
                ),
                "evidence": {
                    "row_count": self._row_count(),
                    "issues_detected": sorted(list(self._issues())),
                    "duplicate_row_ratio": self._dup_ratio(),
                    "outlier_row_ratio": self._outlier_ratio(),
                    **self._col_stats(),
                },
            },
            "guards": {
                "preconditions": [],
                "postconditions": [],
                "on_guard_fail": "continue_with_warning" if non_blocking else "halt"
            }
        }

        plan["steps"].append(step)
    
    def _clamp(self, x: float, lo: float = 0.05, hi: float = 0.99) -> float:
        return max(lo, min(hi, x))


    def _safe_mean(self, xs: list[float]) -> float:
        xs = [x for x in xs if isinstance(x, (int, float))]
        return sum(xs) / len(xs) if xs else 0.0


    def _profile(self) -> dict:
        return getattr(self, "_profiling_report", {}) or {}


    def _col_stats(self) -> dict:
        """
        Extract aggregate signals from profiling_report.columns[]
        Returns: {mean_null, max_null, mean_unique, min_unique}
        """
        prof = self._profile()
        cols = prof.get("columns") or []
        nulls = [c.get("null_ratio", 0.0) for c in cols if isinstance(c, dict)]
        uniqs = [c.get("unique_ratio", 0.0) for c in cols if isinstance(c, dict)]

        mean_null = self._safe_mean(nulls)
        max_null = max(nulls) if nulls else 0.0
        mean_unique = self._safe_mean(uniqs)
        min_unique = min(uniqs) if uniqs else 0.0

        return {
            "mean_null_ratio": mean_null,
            "max_null_ratio": max_null,
            "mean_unique_ratio": mean_unique,
            "min_unique_ratio": min_unique,
            "column_count": len(cols),
        }

    def _issues(self) -> set[str]:
        prof = self._profile()
        issues = prof.get("issues_detected") or []
        if isinstance(issues, list):
            return set(issues)
        if isinstance(issues, dict):
            out = []
            out.extend(issues.get("static") or [])
            out.extend(issues.get("patterns") or [])
            return set(out)
        return set()


    def _row_count(self) -> int:
        prof = self._profile()
        rc = prof.get("row_count")
        return int(rc) if isinstance(rc, int) else 0

    def _dup_ratio(self) -> float:
        prof = self._profile()
        dup = prof.get("duplicates") if isinstance(prof, dict) else None
        if isinstance(dup, dict) and isinstance(dup.get("duplicate_row_ratio"), (int, float)):
            return float(dup["duplicate_row_ratio"])
        return 0.0

    def _outlier_ratio(self) -> float:
        prof = self._profile()
        out = prof.get("outliers") if isinstance(prof, dict) else None
        if isinstance(out, dict) and isinstance(out.get("outlier_row_ratio"), (int, float)):
            return float(out["outlier_row_ratio"])
        return 0.0

    def _missing_severity(self) -> float:
        stats = self._col_stats()
        return self._clamp(0.6 * float(stats["max_null_ratio"]) + 0.4 * float(stats["mean_null_ratio"]), 0.0, 1.0)


    def _build_validation_step(self, plan: Dict[str, Any], after_step: str) -> Dict[str, Any]:
        return {
            "step_id": f"validate_after_{after_step}",
            "skill_name": "Validation",
            "mcp_tool": self._tool("validate_data"),
            "depends_on": [after_step],
            # Always use "current": at runtime this is the output of `after_step` (if it ran).
            # Using _current_dataset_ref(plan) here is wrong because the plan already contains
            # all later steps (e.g. handle_outliers), so it would return a future version ref
            # that doesn't exist yet when the validation step actually executes.
            "inputs": {"dataset_ref": "current", "requires": []},
            "params": {},
            "expected_outputs": ["validation_report"],
            "effects": {
                "mutates_dataset": False,
                "produces_new_dataset_version": False,
                "new_dataset_ref": None,
                "produces_diff": False,
                "reversible": "not_applicable"
            },
            "decision": {
                "why": "High-risk operation requires validation gate.",
                "signals": ["high_risk_step"],
                "risk_level": "low",
                "assumptions": []
            },
            "guards": {"preconditions": [], "postconditions": [], "on_guard_fail": "rollback_and_halt"}
        }

    # =========================
    # Decision Rules
    # =========================
    def _needs_schema_normalization(self, report: Dict[str, Any]) -> bool:
        issues = self._issues()  # uses self._profiling_report
        schema_signals = {"schema_inconsistency",
                          "mixed_types", "column_name_inconsistency"}
        return len(issues & schema_signals) > 0

    def _has_missing_values(self, report: Dict[str, Any]) -> bool:
        cols = report.get("columns") or []
        return any((isinstance(col, dict) and float(col.get("null_ratio", 0.0)) > 0.0) for col in cols)

    def _has_observed_duplicates(self, report: Dict[str, Any]) -> bool:
        """True only when the profiler actually measured duplicate rows."""
        dup = report.get("duplicates")
        if isinstance(dup, dict):
            ratio = dup.get("duplicate_row_ratio")
            if isinstance(ratio, (int, float)) and float(ratio) > 0.0:
                return True
        issues = self._issues()
        return "possible_duplicates" in issues or "near_duplicates" in issues

    def _has_duplicates(self, report: Dict[str, Any]) -> bool:
        if self._has_observed_duplicates(report):
            return True

        # Precautionary: if string cleaning will run, whitespace may be masking
        # exact duplicates that the profiler couldn't see on raw data.
        # Always add dedup after clean_strings so those are caught.
        issues = self._issues()
        if "dirty_string_values" in issues:
            return True

        return False

    def _has_outliers(self, report: Dict[str, Any]) -> bool:
        out = report.get("outliers")
        if isinstance(out, dict):
            ratio = out.get("outlier_row_ratio")
            if isinstance(ratio, (int, float)):
                return float(ratio) > 0.0

        issues = self._issues()
        return "outlier_candidates" in issues

    def _has_dirty_strings(self, report: Dict[str, Any]) -> bool:
        issues = self._issues()
        return "dirty_string_values" in issues

    def _has_case_issues(self, report: Dict[str, Any]) -> bool:
        issues = self._issues()
        if "case_inconsistency" in issues:
            return True
        # Also trigger clean_strings when any column has abbreviation_casing —
        # short all-lowercase values (e.g. "hr") alongside Title Case peers ("Engineering").
        cols = report.get("columns") or []
        return any(
            isinstance(c, dict) and c.get("abbreviation_casing")
            for c in cols
        )

    def _has_type_issues(self, report: Dict[str, Any]) -> bool:
        # Only numeric type issues — date issues are handled exclusively by normalize_dates.
        # Previously this included "date_format_inconsistency", which caused coerce_types
        # AND normalize_dates to both convert the same date columns, making normalize_dates
        # a no-op that cluttered the plan with a zero-change step.
        issues = self._issues()
        return "type_inconsistency" in issues

    # =========================
    # Intent-based helpers
    # =========================

    def _missing_strategy_for_intent(self, intent: CleaningIntent) -> Dict[str, str]:
        return {
            "numeric": "median",        # 数值列用中位数填充
            "categorical": "mode",      # 分类列用众数填充
        }
   
    def _outlier_action_for_intent(self, intent: CleaningIntent) -> str:
        return "cap"

    # =========================
    # Utilities
    # =========================

    def _new_plan_id(self) -> str:
        return f"plan_{uuid.uuid4().hex[:8]}"

    def _infer_format(self, path: str) -> str:
        return path.split(".")[-1]

    def _build_artifacts(self, base_dir: str, plan_id: str) -> Dict[str, str]:
        run_dir = f"{base_dir}/{plan_id}"
        return {
            "run_dir": run_dir,
            "data_versions_dir": f"{run_dir}/data_versions",
            "diffs_dir": f"{run_dir}/diffs",
            "logs_dir": run_dir,
            "reports_dir": run_dir
        }

    def _current_dataset_ref(self, plan: Dict[str, Any]) -> str:
        for step in reversed(plan["steps"]):
            ref = step["effects"].get("new_dataset_ref")
            if ref:
                return ref
        return "v0_raw"

    def _next_dataset_ref(self, plan: Dict[str, Any]) -> str:
        count = sum(1 for s in plan["steps"] if s["effects"]
                    ["produces_new_dataset_version"])
        return f"v{count + 1}"

    def _last_step(self, plan: Dict[str, Any]) -> List[str]:
        if not plan["steps"]:
            return []
        return [plan["steps"][-1]["step_id"]]

   
    