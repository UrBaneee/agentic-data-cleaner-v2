# agent/llm_planner.py

from __future__ import annotations

import json
import logging
import os
import uuid
import yaml
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.contracts.plan import (
    normalize_plan,
    validate_plan,
    AVAILABLE_TOOLS,
    RULE_TOOLS,
    DATA_MUTATING_TOOLS,
    READ_ONLY_TOOLS,
    VALID_DATASET_REFS,
)
from agent.call_context import (
    CURRENT, BudgetExhausted, PlanningFailed, ReplyTruncated)
from agent.llm_provider import LLMProvider
from agent.planner import CleaningPlanner, _intent_payload
from agent.skill_registry import SkillRegistry
from mcp_server.tools.column_stats import STATS_KEYS

logger = logging.getLogger(__name__)


# Added to the user prompt only when the intent carries `constraints`.
# The system prompt is the same for every request; rule-only tools are
# introduced in the user prompt of the requests that can use them.
_PROMPT_MUTATING_TOOLS = tuple(t for t in DATA_MUTATING_TOOLS if t not in RULE_TOOLS)

_CONSTRAINTS_PROMPT = """
## Enforced Permissions
`Intent.constraints.permissions` is enforced by code. Plan only within it:
- Values may change only in `write_columns`; a column not listed there cannot be filled, coerced, reformatted or cleaned.
- `row_removal` lists the rows that may be removed: "exact_duplicate" (identical in every cell, method "exact" without subset) and "other" (every other removal, including fuzzy or subset deduplication).
- When `schema_change` is false, do not rename or add columns (no snake_case normalize_schema, no outlier action "flag"), and refer to columns by their current names.
- Outliers are never clipped or removed: do not plan handle_outliers with action "clip" or "remove".
- Missing numeric values are never filled statistically. handle_missing fills a blank amount only from a checked rule in `unit_price_rules`; for that, plan handle_missing and do not list the amount column in its skip_columns. This overrides the general guidance on which columns to skip.
Steps outside these permissions are narrowed or skipped.
"""


_REPAIR_PROMPT = """
## Magnitude repair
A unit-price rule covers an amount column in `write_columns`, so one more mutating tool is available: mcp_tool "repair_magnitude". It repairs an amount scaled by a power of ten where only one repair is possible; code decides which cells. Plan it once, with empty params, decision.risk_level "medium" and decision.confidence 0.9, after handle_missing and normalize_dates and before deduplicate.
"""


def _can_repair(intent: Any) -> bool:
    """True when a unit-price rule's amount column may be written."""
    block = intent.get("constraints") if isinstance(intent, dict) else None
    if not block:
        return False
    write = set((block.get("permissions") or {}).get("write_columns") or [])
    return any(r.get("amount_column") in write for r in block.get("unit_price_rules") or [])


def rule_fallback_allowed() -> bool:
    """CLEANER_NO_RULE_FALLBACK=1 turns a failed plan into `planning_failed`."""
    return os.getenv("CLEANER_NO_RULE_FALLBACK", "") != "1"


def _prompt_copy(report: Dict[str, Any], intent: Dict[str, Any]):
    """The prompt sees base names only and no timestamps (S14).

    The descriptive column statistics (C6) stay out until their effect on the
    plans has been measured.
    """
    def base(value: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: v for k, v in value.items() if k != "generated_at"}
        if isinstance(out.get("dataset_path"), str):
            out["dataset_path"] = Path(out["dataset_path"]).name
        return out

    shown = base(report)
    if isinstance(shown.get("columns"), list):
        shown["columns"] = [{k: v for k, v in c.items() if k not in STATS_KEYS}
                            for c in shown["columns"]]
    return shown, base(intent) if isinstance(intent, dict) else intent


class LLMPlanner:
    """
    LLM-driven planner that generates cleaning plans using an LLM,
    with automatic fallback to the rule-based CleaningPlanner.

    Has the SAME build_plan() interface as CleaningPlanner.
    """

    def __init__(
        self,
        skill_registry: SkillRegistry,
        llm_provider: Optional[LLMProvider] = None,
        fallback_planner: Optional[CleaningPlanner] = None,
        max_retries: int = 2,
    ):
        self.skill_registry = skill_registry
        self.llm = llm_provider or LLMProvider()
        self.fallback = fallback_planner or CleaningPlanner(skill_registry)
        self.max_retries = max_retries
        self._skill_catalog_cache: Optional[str] = None

    # =========================
    # Public API (same interface as CleaningPlanner)
    # =========================

    def build_plan(
        self,
        dataset_path: str,
        profiling_report: Dict[str, Any],
        intent: Any,
        global_constraints: Dict[str, Any],
        artifacts_base_dir: str,
        include_profiling_step: bool = True,
        feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Same interface as CleaningPlanner.build_plan(), plus optional feedback.

        Args:
            feedback: Text from a previous round's scorecard describing what
                      still needs fixing. Appended to the LLM user prompt.
        """
        intent_dict = _intent_payload(intent)

        try:
            plan = self._generate_plan_with_llm(
                dataset_path=dataset_path,
                profiling_report=profiling_report,
                intent=intent_dict,
                global_constraints=global_constraints,
                artifacts_base_dir=artifacts_base_dir,
                include_profiling_step=include_profiling_step,
                feedback=feedback,
            )
            plan["plan_notes"] = "Generated by LLM planner"
            # 附录 D F2 / C3: this silent fallback used to leave no trace of
            # which planner actually ran anywhere in the MCP response --
            # MAEDA could request planner_mode="llm" and have no way to tell
            # it got rule-planned instead. Recorded on the plan itself so
            # run_two_stage/clean_dataset can surface it in execution_plan.
            plan["planner_mode_used"] = "llm"
            plan["planner_fallback_reason"] = None
            return plan

        except Exception as e:
            context = CURRENT.get()
            over_budget = (context is not None and context.deadline is not None
                           and getattr(e, "reason", None) == "budget_exhausted")
            if over_budget or not rule_fallback_allowed():
                if isinstance(e, PlanningFailed):
                    raise
                raise PlanningFailed("provider_error", str(e)) from e
            logger.warning(
                "LLM planner failed: %s. Falling back to rule-based planner.", e
            )
            plan = self.fallback.build_plan(
                dataset_path=dataset_path,
                profiling_report=profiling_report,
                intent=intent,
                global_constraints=global_constraints,
                artifacts_base_dir=artifacts_base_dir,
                include_profiling_step=include_profiling_step,
            )
            plan["plan_notes"] = "Generated by rule-based planner (LLM fallback)"
            plan["planner_mode_used"] = "rule"
            plan["planner_fallback_reason"] = str(e)
            return plan

    # =========================
    # Core LLM planning
    # =========================

    def _generate_plan_with_llm(
        self,
        dataset_path: str,
        profiling_report: Dict[str, Any],
        intent: Dict[str, Any],
        global_constraints: Dict[str, Any],
        artifacts_base_dir: str,
        include_profiling_step: bool,
        feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Core LLM planning logic with retry."""

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            dataset_path=dataset_path,
            profiling_report=profiling_report,
            intent=intent,
            global_constraints=global_constraints,
            include_profiling_step=include_profiling_step,
            feedback=feedback,
        )

        last_error = None
        reason = "provider_error"
        context = CURRENT.get()
        for attempt in range(self.max_retries + 1):
            remaining = context.remaining() if context else None
            if remaining is not None and remaining <= 0:
                raise BudgetExhausted(f"planning budget exhausted after {attempt} attempts")
            answered = False
            try:
                if attempt > 0:
                    retry_prompt = (
                        user_prompt
                        + f"\n\n--- RETRY (attempt {attempt + 1}) ---\n"
                        + f"Your previous response failed validation: {last_error}\n"
                        + "Please fix the issue and output valid plan JSON."
                    )
                else:
                    retry_prompt = user_prompt

                raw_plan = self.llm.generate_json(system_prompt, retry_prompt)
                answered = True
                # An empty list is a plan with nothing to do; no list at all is
                # not a plan, and would otherwise be filled in as an empty one.
                if not (isinstance(raw_plan, dict) and isinstance(raw_plan.get("steps"), list)):
                    raise ValueError("the reply has no steps")

                plan = self._postprocess_plan(
                    raw_plan,
                    dataset_path=dataset_path,
                    intent=intent,
                    global_constraints=global_constraints,
                    artifacts_base_dir=artifacts_base_dir,
                )

                validate_plan(plan)
                if not _can_repair(intent) and any(
                        step["mcp_tool"] in RULE_TOOLS for step in plan["steps"]):
                    raise ValueError(f"{RULE_TOOLS[0]} is not available for this request")
                return plan

            except BudgetExhausted:
                raise
            except ReplyTruncated:
                if context:
                    context.usage.attempts_failed += 1
                raise
            except Exception as e:
                last_error = str(e)
                reason = ("plan_validation" if answered
                          else "invalid_json" if isinstance(e, ValueError)
                          else "provider_error")
                if context:
                    context.usage.attempts_failed += 1
                logger.warning("LLM plan attempt %d failed: %s", attempt + 1, e)

        remaining = context.remaining() if context else None
        if remaining is not None and remaining <= 0:
            reason = "budget_exhausted"
        raise PlanningFailed(
            reason,
            f"LLM planner failed after {self.max_retries + 1} attempts. "
            f"Last error: {last_error}"
        )

    # =========================
    # Prompt Construction
    # =========================

    def _build_system_prompt(self) -> str:
        """System prompt that teaches the LLM the tool catalog and plan schema."""

        skill_catalog = self._get_skill_catalog()
        available_tools = json.dumps(sorted(AVAILABLE_TOOLS - set(RULE_TOOLS)), indent=2)
        valid_refs = json.dumps(sorted(list(VALID_DATASET_REFS)), indent=2)

        return f"""You are a data cleaning planner. You analyze a dataset profiling report and produce a JSON cleaning plan.

## Your Role
Given a profiling report describing a dataset's quality issues, you decide which cleaning steps to run, in what order, and with what parameters. You think carefully about the data semantics revealed by the profiling report.

## Available Tools (Skill Catalog)
{skill_catalog}

## Valid Tool Names (for mcp_tool field)
{available_tools}

## Common Valid Dataset References (for inputs.dataset_ref field)
{valid_refs}
Note: Any reference matching the pattern v<number> or v<number>_raw is also valid (e.g., v4, v5, v6_raw).

## Plan Schema
You MUST output a JSON object with this exact structure:
{{
  "intent": {{
    "dataset_path": "<string: path to the dataset>",
    "detected_issues": ["<list of issue strings detected in profiling>"]
  }},
  "steps": [
    {{
      "step_id": "<unique string id, e.g. step_01_profiling>",
      "skill_name": "<human-readable name>",
      "mcp_tool": "<MUST be one of the valid tool names listed above>",
      "depends_on": ["<list of step_ids this step depends on>"],
      "inputs": {{
        "dataset_ref": "<MUST be a valid dataset reference>",
        "requires": []
      }},
      "params": {{}},
      "expected_outputs": [],
      "effects": {{
        "mutates_dataset": <true|false>,
        "produces_new_dataset_version": <true|false>,
        "new_dataset_ref": "<next version like v1, v2, ... or null if non-mutating>",
        "produces_diff": <true|false>,
        "reversible": "<reversible_with_diff|not_applicable|fully_reversible>"
      }},
      "decision": {{
        "why": "<explanation of why this step is needed based on profiling evidence>",
        "signals": ["<what evidence triggered this>"],
        "risk_level": "<low|medium|high>",
        "assumptions": [],
        "confidence": <float 0.0-1.0>
      }},
      "guards": {{
        "preconditions": [],
        "postconditions": [],
        "on_guard_fail": "<halt|rollback_and_halt|continue_with_warning>"
      }}
    }}
  ]
}}

## Critical Rules
1. mcp_tool MUST be exactly one of the valid tool names. No aliases, no inventions.
2. dataset_ref MUST be a valid dataset reference (current, v0_raw, v1, v2, etc.). inputs.requires MUST stay an empty list: express ordering with depends_on only.
3. Steps that mutate data ({', '.join(_PROMPT_MUTATING_TOOLS)}) MUST set produces_new_dataset_version=true, produces_diff=true, and provide a new_dataset_ref (v1, v2, v3...).
4. Non-mutating steps ({', '.join(READ_ONLY_TOOLS)}) MUST set produces_new_dataset_version=false, produces_diff=false, new_dataset_ref=null.
5. Dataset version tracking — THIS IS CRITICAL, follow these rules exactly:
   - The initial raw dataset is "v0_raw".
   - The FIRST mutating step reads from "v0_raw" and produces "v1".
   - The SECOND mutating step reads from "v1" (or "current") and produces "v2".
   - The THIRD mutating step reads from "v2" (or "current") and produces "v3".
   - Non-mutating steps (extract_patterns, validate_data, compute_metrics, generate_report) MUST use "current" as their dataset_ref. "current" always resolves to the latest version produced so far.
   - NEVER use "v0_raw" for steps that come after a mutating step — they would read the uncleaned data instead of the cleaned version.
6. Logical ordering — follow this EXACT pipeline order when including cleaning steps:
   clean_strings → coerce_types → normalize_schema → handle_missing → normalize_dates → deduplicate → handle_outliers
   - clean_strings FIRST: converts pseudo-nulls to real NaN, trims whitespace, normalizes case.
   - coerce_types SECOND: converts numeric-looking object columns to float64 (creates new NaNs → handled next).
   - normalize_schema THIRD: renames columns to snake_case.
   - handle_missing FOURTH: fills NaNs produced by all three steps above.
   - normalize_dates FIFTH: standardizes date string formats to ISO 8601.
   - deduplicate SIXTH: after all normalization so fuzzy matching works on clean values.
   - handle_outliers LAST data mutation: clips extreme numeric values.
   Then: validation → metrics → report.
7. confidence should reflect how certain you are that the step is appropriate given the profiling evidence. Strong evidence = higher confidence. Weak or ambiguous evidence = lower confidence.
8. Risk levels:
   - high: deduplicate
   - medium: normalize_schema, handle_missing, handle_outliers, clean_strings, coerce_types, normalize_dates
   - low: everything else (profiling, extract_patterns, validate_data, compute_metrics, generate_report)
9. on_guard_fail: use "continue_with_warning" for non-critical analysis steps. Use "halt" for cleaning steps. Use "rollback_and_halt" for validation gates after high-risk steps.
10. ONLY include cleaning steps (clean_strings, coerce_types, normalize_schema, handle_missing, normalize_dates, deduplicate, handle_outliers) that the profiling report suggests are needed. Do not add cleaning steps for issues not found:
    - Include clean_strings if issues_detected contains "dirty_string_values" or "case_inconsistency".
    - Include coerce_types if issues_detected contains "type_inconsistency" (object columns with numeric values).
    - Include normalize_schema if column names have spaces, mixed casing, or inconsistency.
    - Include handle_missing if issues_detected contains "missing_values".
    - Include normalize_dates if issues_detected contains "date_format_inconsistency".
    - Include deduplicate if issues_detected contains "possible_duplicates" or "near_duplicates".
    - Include handle_outliers if issues_detected contains "outlier_candidates".
11. ALWAYS include these mandatory steps regardless of profiling results:
    - extract_patterns: MUST be included early in the plan (after profiling if present, before cleaning steps). It is a non-blocking analysis step.
    - compute_metrics: MUST be included near the end.
    - generate_report: MUST be the final step.
12. Output ONLY the JSON plan object. No additional text, explanation, or markdown outside the JSON.
13. For handle_missing params, you MUST analyze each column in the profiling report and decide per-column:
    - Set "strategy": {{"numeric": "median", "categorical": "mode"}} (numeric: median|mean|zero|knn; categorical: mode|empty|encode_missing). No other strategy values exist.
    - handle_missing only fills values. It never removes rows; include a deduplicate step if duplicates should be removed.
    - Build "skip_columns": a list of column names that should NOT be imputed. Add a column to skip_columns if ANY of these conditions apply:
      (a) Its null_ratio > 0.5 — the column is mostly empty, filling would fabricate data.
      (b) It is an optional attribute where null is a valid/meaningful state (e.g., sleeve_length, fit, length for non-applicable product categories).
      (c) It is a derived/formula/computed column (names containing per_unit, total_, _after_, before_, discount, margin, ratio) — these should be recalculated, not filled.
      (d) It is a free-text or notes column (e.g., remarks, comments, description) — filling with mode is nonsensical.
    - Set "null_threshold": 0.5 as a safety net to auto-skip any column the LLM missed that is >50% null.
    - Example: {{"strategy": {{"numeric": "median", "categorical": "mode"}}, "skip_columns": ["sleeve_length", "fit", "length", "per_unit_after_discount", "remarks"], "null_threshold": 0.5}}
14. For handle_outliers params, you MUST analyze each numeric column and decide which to skip:
    - Build "skip_columns": a list of numeric column names that should NOT be clipped. Add a column to skip_columns if ANY of these conditions apply:
      (a) It represents sales, revenue, financial amounts, or monetary values (names containing sls_, gm_, revenue, cost, price, amount, margin, discount, profit) — extreme values are real business data.
      (b) It represents counts or quantities (names containing units, qty, quantity, count, inventory) — large orders are legitimate.
      (c) It is an ID, code, or key column — numeric but not a measurement. Detect by:
          - Column name contains: _id, _number, _code, _key, _no, _num, sku, style, item, material, org, store, location, vendor, customer, account, order (as identifiers).
          - Example values are large integers that look like codes (e.g., 485766216, 766216) rather than measurements.
          - Low unique_ratio but int64 type suggests a categorical identifier, not a continuous variable.
      (d) It represents dates encoded as numbers (year, month, day, timestamp).
    - Only let clipping apply to columns where extreme values likely indicate data errors (e.g., age, percentage, rating, score with known bounded ranges).
    - When in doubt about whether a numeric column is an ID or a measurement, add it to skip_columns — it is safer to NOT clip than to clip an ID.
    - Parameter names are checked strictly: unknown parameters, or ones that do not belong to the chosen method, are rejected.
      method is "iqr" (default; optional iqr_multiplier >= 1.5), "zscore" (optional z_threshold) or "quantile_clip" (optional lower_q, upper_q). action is "clip", "flag" or "remove".
    - Example: {{"skip_columns": ["sls_rtl", "sls_unt", "gm_product", "style", "merch_org_id", "item_number"], "method": "iqr"}}
15. For normalize_schema params, specify: {{"rename_strategy": "snake_case"}}.
16. Insert a validate_data step after any high-risk (deduplicate) step with on_guard_fail="rollback_and_halt".
17. For clean_strings params, analyze the profiling report and set:
    - "operations": ["trim", "collapse_whitespace", "strip_nonprintable", "normalize_empty"] (default, keep all)
    - "case_columns": list of LOW-CARDINALITY object column names where case_inconsistent=True in the profiling report.
      Only include columns that are clearly categorical (e.g. department, status, country — NOT names, emails, free-text).
      Example: {{"operations": ["trim", "collapse_whitespace", "strip_nonprintable", "normalize_empty"], "case_columns": ["department", "status"]}}
18. For coerce_types params, look at the profiling report columns and:
    - Set "numeric_columns": list of column names where looks_numeric=True AND inferred_type="object".
    - Do NOT add date columns here — date handling is done exclusively by normalize_dates (step 5).
    - Do NOT add "date_columns" to coerce_types params at all.
    - Example: {{"numeric_columns": ["age", "salary", "price"]}}
19. For normalize_dates params:
    - Set "date_columns": list of column names where looks_date=True AND inferred_type="object".
    - "output_format": "%Y-%m-%d" (ISO 8601, default — omit unless caller wants a different format).
    - Example: {{"date_columns": ["hire_date", "created_at", "order_date"]}}"""

    # 附录 CS.2 条件 2 (裁定见 CT.3 / CV.3). MAEDA puts `glossary_coverage` in
    # the intent payload and this planner dumps the whole intent into the
    # prompt, so the field reaches the planning LLM either way. CU.1 measured
    # it as NOT constant across 阶段 4's evaluation suite (2 of 6 data sources,
    # 13 of 100 cases, resolve to "absent"), which is exactly the case CS.2
    # flagged: an unexplained key that a planner can reasonably read as "the
    # context here is thin", and whose most natural response to thin context
    # is to plan fewer cleaning steps — i.e. to move the very quantity 阶段 4
    # measures. The text below states the field's meaning and forbids that
    # reading. It is emitted only when the key is actually present, so a
    # caller that never sends it (CLI / offline / rule-mode paths) does not
    # get a paragraph about a field it will not see.
    _GLOSSARY_COVERAGE_GUIDANCE = """
## Reading `glossary_coverage` (a field of the Intent above)
`glossary_coverage` says how much of this dataset the caller's curated business glossary covers (the `glossary` array in the Intent). It describes the availability of WRITTEN BUSINESS DEFINITIONS and nothing else — not data quality, not data volume, not how trustworthy the data is.
- "full": every column in scope has a curated definition.
- "partial": some columns have one, others do not.
- "absent": no curated definition is available for this data source.

How to use it:
- It affects ONLY HOW YOU WORD your reasoning (`decision.why`, `decision.assumptions`). It MUST NOT affect which steps you include, their order, their params, their `risk_level`, or their `confidence`. Given the same profiling report, the plan you output under "absent" must be the same plan you would output under "full".
- "absent" is NOT a signal that the data is unreliable or that you have too little context, and it is NOT a reason to be cautious or to plan fewer cleaning steps. It means nobody wrote the definitions down.
- For a column with no glossary entry, do not state a business definition you inferred from its name (e.g. "revenue is net of refunds", "status 'C' means cancelled"). Give the mechanical reason the profiling report supports ("38% null", "mixed date formats") and put any semantic guess in `decision.assumptions` instead of asserting it in `decision.why`.
- This does not weaken Critical Rules 13 and 14. Their name-based `skip_columns` heuristics (identifiers, monetary columns, derived columns, free-text columns) are conservative safety checks about how a column may be TREATED, not claims about what it MEANS. Keep applying them in full.
"""

    def _glossary_coverage_section(self, intent: Dict[str, Any]) -> str:
        """Guidance for `glossary_coverage`, or "" when the caller omitted it."""
        if isinstance(intent, dict) and "glossary_coverage" in intent:
            return self._GLOSSARY_COVERAGE_GUIDANCE
        return ""

    def _build_user_prompt(
        self,
        dataset_path: str,
        profiling_report: Dict[str, Any],
        intent: Dict[str, Any],
        global_constraints: Dict[str, Any],
        include_profiling_step: bool,
        feedback: Optional[str] = None,
    ) -> str:
        """User prompt with the specific dataset context."""

        dataset_path = Path(dataset_path).name
        profiling_report, intent = _prompt_copy(profiling_report, intent)
        truncated_report = self._truncate_profiling_report(profiling_report, intent)

        glossary_section = self._glossary_coverage_section(intent)

        constraints_section = (
            _CONSTRAINTS_PROMPT if "constraints" in (intent or {}) else "")
        if _can_repair(intent):
            constraints_section += _REPAIR_PROMPT

        feedback_section = ""
        if feedback:
            feedback_section = f"""
## Previous Round Feedback
This is a FOLLOW-UP cleaning round. A previous round already ran and produced the dataset you see in the profiling report above. The scorecard from that round identified remaining issues:

{feedback}

Based on this feedback, generate a NEW cleaning plan that addresses the remaining issues. Do NOT repeat cleaning steps that already succeeded — focus only on what still needs fixing. If normalize_schema already ran (column names are already snake_case), do NOT include it again."""

        return f"""Generate a cleaning plan for this dataset.

## Dataset
- Path: {dataset_path}
- Format: {dataset_path.split(".")[-1]}

## Profiling Report
```json
{json.dumps(truncated_report, indent=2, ensure_ascii=False)}
```

## Intent
```json
{json.dumps(intent, indent=2, ensure_ascii=False)}
```
{glossary_section}{constraints_section}
## Global Constraints
```json
{json.dumps(global_constraints, indent=2, ensure_ascii=False)}
```

## Configuration
- include_profiling_step: {include_profiling_step}
  (If false, do NOT include a profile_dataset step; profiling was already done in stage 1.)
{feedback_section}
Analyze the profiling report carefully, decide which cleaning steps are needed based on the evidence, and output the plan JSON."""

    def user_prompt_template(self) -> str:
        """Every fixed text of the user prompt, rendered over placeholders (S12)."""
        columns = [{"name": f"c{i}"} for i in range(self._TRUNCATE_BUDGET + 1)]
        return self._build_user_prompt(
            dataset_path="data.csv", profiling_report={"columns": columns},
            intent={"constraints": {"permissions": {"write_columns": ["c0"]},
                                    "unit_price_rules": [{"amount_column": "c0"}]},
                    "glossary_coverage": "absent"},
            global_constraints={}, include_profiling_step=False, feedback="<feedback>")

    def _get_skill_catalog(self) -> str:
        """
        Build a text description of all available skills from YAML files.
        Cached after first call.
        """
        if self._skill_catalog_cache is not None:
            return self._skill_catalog_cache

        skills_dir = Path(__file__).parent.parent / "skills"
        catalog_parts = []

        for yaml_path in sorted(skills_dir.glob("*.yaml")):
            try:
                with open(yaml_path, "r", encoding="utf-8") as f:
                    skill = yaml.safe_load(f)
                if not isinstance(skill, dict):
                    continue

                params_block = ""
                if skill.get("params_schema"):
                    params_block = (
                        f"- params_schema:\n"
                        f"{json.dumps(skill['params_schema'], indent=2, ensure_ascii=False)}\n"
                    )

                catalog_parts.append(
                    f"### {skill.get('skill_name', yaml_path.stem)}\n"
                    f"- mcp_tool: {skill.get('mcp_tool', 'unknown')}\n"
                    f"- description: {(skill.get('description') or '').strip()}\n"
                    f"- when_to_use: {json.dumps(skill.get('when_to_use', []))}\n"
                    f"- inputs: {json.dumps(skill.get('inputs', []))}\n"
                    f"- outputs: {json.dumps(skill.get('outputs', []))}\n"
                    f"- decision_signals: {json.dumps(skill.get('decision_signals', []))}\n"
                    f"- risks: {json.dumps(skill.get('risks', []))}\n"
                    f"- reversibility: {skill.get('reversibility', 'unknown')}\n"
                    + params_block
                )
            except Exception:
                continue

        self._skill_catalog_cache = "\n".join(catalog_parts)
        return self._skill_catalog_cache

    _TRUNCATE_BUDGET = 50

    def _truncate_profiling_report(
        self, report: Dict[str, Any], intent: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Truncate the profiling report to keep within token limits.

        附录 U.8: relevance-first, not positional. When intent carries a
        column_scope, every column named there survives truncation even if
        it falls past the budget in file order (the old `columns[:50]` slice
        silently hid column 51+ regardless of whether it was the one column
        the analysis actually needed). Budget overflow from scope columns
        alone is accepted — TB3's column_scope is meant to be small.
        Without intent, behavior is unchanged: plain positional slice.
        """
        truncated = dict(report)
        columns = truncated.get("columns", [])
        if len(columns) <= self._TRUNCATE_BUDGET:
            return truncated

        scope_columns = set(
            ((intent or {}).get("column_scope") or {}).get("columns") or []
        )
        if not scope_columns:
            truncated["columns"] = columns[: self._TRUNCATE_BUDGET]
            truncated["_note"] = (
                f"Truncated: showing {self._TRUNCATE_BUDGET} of {len(columns)} columns"
            )
            return truncated

        scoped = [c for c in columns if c.get("name") in scope_columns]
        remaining_budget = max(self._TRUNCATE_BUDGET - len(scoped), 0)
        rest = [c for c in columns if c.get("name") not in scope_columns]
        kept = scoped + rest[:remaining_budget]
        omitted = len(columns) - len(kept)

        truncated["columns"] = kept
        if omitted > 0:
            truncated["_note"] = (
                f"Truncated: showing {len(kept)} of {len(columns)} columns "
                f"({len(scoped)} kept for column_scope relevance, "
                f"{omitted} omitted)"
            )
        return truncated

    # =========================
    # Post-processing
    # =========================

    def _postprocess_plan(
        self,
        raw_plan: Dict[str, Any],
        dataset_path: str,
        intent: Dict[str, Any],
        global_constraints: Dict[str, Any],
        artifacts_base_dir: str,
    ) -> Dict[str, Any]:
        """
        Ensure the plan has all required fields.
        Inject defaults for anything the LLM missed.
        Does NOT modify semantic fields (tool names, step order).
        """

        # Ensure intent
        if "intent" not in raw_plan:
            raw_plan["intent"] = intent

        intent_obj = raw_plan["intent"]
        intent_obj["dataset_path"] = dataset_path  # the model only saw the base name
        if "detected_issues" not in intent_obj:
            intent_obj["detected_issues"] = intent.get("detected_issues", [])

        # Ensure steps is a list
        if "steps" not in raw_plan or not isinstance(raw_plan["steps"], list):
            raw_plan["steps"] = []

        raw_plan.pop("dropped_requires", None)

        # Patch each step for missing structural fields
        for step in raw_plan["steps"]:
            if "depends_on" not in step:
                step["depends_on"] = []
            if "inputs" not in step:
                step["inputs"] = {"dataset_ref": "current"}
            if "dataset_ref" not in step["inputs"]:
                step["inputs"]["dataset_ref"] = "current"
            # `requires` would look up an earlier output by name at run time and
            # fail the step on a name nothing produced. No tool reads such a
            # value and a model cannot know the names, so none is kept; order is
            # what depends_on says. What was there is recorded.
            asked = step["inputs"].get("requires")
            if asked:
                raw_plan.setdefault("dropped_requires", []).append(
                    {"step_id": step.get("step_id"), "requires": asked})
            step["inputs"]["requires"] = []
            if "params" not in step:
                step["params"] = {}
            if "expected_outputs" not in step:
                step["expected_outputs"] = []

            # effects
            if "effects" not in step:
                step["effects"] = {
                    "mutates_dataset": False,
                    "produces_new_dataset_version": False,
                    "new_dataset_ref": None,
                    "produces_diff": False,
                    "reversible": "not_applicable",
                }
            effects = step["effects"]
            if "produces_new_dataset_version" not in effects:
                effects["produces_new_dataset_version"] = False
            if "produces_diff" not in effects:
                effects["produces_diff"] = False

            # decision
            if "decision" not in step:
                step["decision"] = {
                    "why": "LLM-generated step",
                    "signals": [],
                    "risk_level": "medium",
                    "assumptions": [],
                    "confidence": 0.70,
                }
            decision = step["decision"]
            if "confidence" not in decision:
                decision["confidence"] = 0.70
            if "risk_level" not in decision:
                decision["risk_level"] = "medium"

            # guards
            if "guards" not in step:
                step["guards"] = {
                    "preconditions": [],
                    "postconditions": [],
                    "on_guard_fail": "halt",
                }

        # Canonical tool names and forced effects, before anything keys on them
        normalize_plan(raw_plan)

        # Fix dataset_ref version chain
        self._fix_dataset_ref_chain(raw_plan["steps"])

        # Plan-level metadata (not required by validate_plan, but used by executor/runner)
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"
        raw_plan.setdefault("plan_id", plan_id)
        raw_plan.setdefault("created_at", datetime.utcnow().isoformat() + "Z")
        raw_plan.setdefault("global_constraints", global_constraints)
        raw_plan.setdefault(
            "inputs",
            {
                "dataset_path": dataset_path,
                "dataset_format": dataset_path.split(".")[-1],
            },
        )
        raw_plan.setdefault(
            "artifacts", self._build_artifacts(artifacts_base_dir, plan_id)
        )
        raw_plan.setdefault(
            "fallback_policy", {"on_tool_error": "halt", "max_retries": 1}
        )

        return raw_plan

    @staticmethod
    def _fix_dataset_ref_chain(steps: List[Dict[str, Any]]) -> None:
        """
        Fix dataset_ref version chain errors from LLM output.

        After a mutating step produces a new version (e.g., v1), all subsequent
        steps should reference "current" or the latest version — NOT "v0_raw".
        This method detects and corrects such errors.
        """
        latest_version: Optional[str] = None  # None means no mutation yet

        for step in steps:
            tool = step.get("mcp_tool", "")
            effects = step.get("effects", {})
            inputs = step.get("inputs", {})
            dataset_ref = inputs.get("dataset_ref", "current")

            # If a previous mutating step has already produced a version,
            # and this step still references "v0_raw" or "v0", fix it.
            if latest_version is not None:
                if dataset_ref in ("v0_raw", "v0", "raw", "initial"):
                    inputs["dataset_ref"] = "current"

            # Track the latest version produced by mutating steps
            # (new_dataset_ref is optional: the executor numbers versions itself.)
            if tool in DATA_MUTATING_TOOLS and effects.get("produces_new_dataset_version"):
                latest_version = effects.get("new_dataset_ref") or tool

    @staticmethod
    def _build_artifacts(base_dir: str, plan_id: str) -> Dict[str, str]:
        """Same as CleaningPlanner._build_artifacts."""
        run_dir = f"{base_dir}/{plan_id}"
        return {
            "run_dir": run_dir,
            "data_versions_dir": f"{run_dir}/data_versions",
            "diffs_dir": f"{run_dir}/diffs",
            "logs_dir": run_dir,
            "reports_dir": run_dir,
        }
