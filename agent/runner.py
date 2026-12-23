# agent/runner.py
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

from agent.contracts.constraints import has_constraints, validate_constraints
from agent.enforcement import Enforcer
from agent.row_map import RowTracker
from mcp_server.tools._utils import read_raw
from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS, normalize_plan
from agent.executor import PlanExecutor
from agent.planner import CleaningPlanner
from agent.plan_review import cli_review_plan, format_plan_summary
from agent.skill_registry import SkillRegistry
from mcp_server.client import MCPClient
from mcp_server.tools._utils import ingest_dataset, write_json

load_dotenv()


def _latest_csv_in(dir_path: str) -> str:
    p = Path(dir_path)
    if not p.exists():
        return ""
    cands = list(p.glob("*.csv"))
    if not cands:
        return ""
    cands.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return str(cands[0])


def _resolve_final_dataset_path(run_log_2: dict, run_dir_2: str) -> str:
    # 1) best: run_state exported it
    p = run_log_2.get("current_dataset_path")
    if p:
        return str(p)

    # 2) fallback: last dataset version record
    versions = run_log_2.get("dataset_versions") or []
    if versions:
        last = versions[-1]
        if isinstance(last, dict) and last.get("path"):
            return str(last["path"])

    # 3) fallback: newest CSV in stage2/data_versions
    return _latest_csv_in(str(Path(run_dir_2) / "data_versions"))


def _write_manifest(
    *,
    run_root_path: Path,
    run_dir_1: str,
    run_dir_2: str,
    plan2_path: Path,
    run_log_1_path: Path,
    run_log_2_path: Path,
    final_dataset_path: str,
    final_report_path: str,
) -> str:
    stage2 = Path(run_dir_2)
    reports_dir = stage2 / "reports"
    data_versions_dir = stage2 / "data_versions"
    diffs_dir = stage2 / "diffs"

    reports_dir.mkdir(parents=True, exist_ok=True)

    # Collect files (best-effort)
    data_versions = []
    if data_versions_dir.exists():
        data_versions = sorted(
            [str(p) for p in data_versions_dir.glob("*.csv")],
            key=lambda s: s
        )

    diff_paths = []
    if diffs_dir.exists():
        diff_paths = sorted(
            [str(p) for p in diffs_dir.glob("*.diff.json")],
            key=lambda s: s
        )

    # Optional outputs
    scorecard_path = str(reports_dir / "scorecard.json")
    if not Path(scorecard_path).exists():
        scorecard_path = ""

    changelog_path = str(reports_dir / "changelog.json")
    if not Path(changelog_path).exists():
        changelog_path = ""

    profile_before_path = str(
        Path(run_dir_1) / "reports" / "step_01_profile.json")
    if not Path(profile_before_path).exists():
        profile_before_path = ""

    profile_after_path = str(reports_dir / "profile_after.json")
    if not Path(profile_after_path).exists():
        profile_after_path = ""

    manifest = {
        "run_root": str(run_root_path),
        "stage1_dir": str(Path(run_dir_1)),
        "stage2_dir": str(Path(run_dir_2)),

        "plan_stage2_path": str(plan2_path),

        "run_log_stage1_path": str(run_log_1_path),
        "run_log_stage2_path": str(run_log_2_path),

        "final_dataset_path": final_dataset_path,
        "final_report_path": final_report_path,

        "profile_before_path": profile_before_path,
        "profile_after_path": profile_after_path,

        "diff_paths": diff_paths,
        "data_versions": data_versions,

        "scorecard_path": scorecard_path,
        "changelog_path": changelog_path,
    }

    manifest_path = reports_dir / "manifest.json"
    # MAEDA reads this file (定案 #16: "MAEDA 不读半成品") -- atomic write.
    write_json(manifest, manifest_path)
    return str(manifest_path)

def _build_feedback(scorecard: Dict[str, Any]) -> Optional[str]:
    """
    Analyze a scorecard and produce actionable feedback for a follow-up round.
    Returns None if there's nothing actionable to improve.
    """
    lines: list[str] = []

    metrics = scorecard.get("metrics", {})
    diagnostics = scorecard.get("diagnostics", {})

    # Check scored metrics
    for name, m in metrics.items():
        score = m.get("score_0to1", 1.0)
        if score < 1.0:
            if name == "missing_mean_null_ratio":
                lines.append(
                    f"- Missing data WORSENED: mean null_ratio went from "
                    f"{m['before']:.4f} to {m['after']:.4f} (score={score:.2f}). "
                    f"Check if handle_missing introduced nulls or dropped valid data."
                )
            elif name == "duplicate_row_ratio":
                lines.append(
                    f"- Duplicates INCREASED: ratio went from "
                    f"{m['before']:.4f} to {m['after']:.4f} (score={score:.2f}). "
                    f"Consider running deduplicate."
                )
            elif name == "outlier_row_ratio":
                lines.append(
                    f"- Outlier ratio INCREASED: went from "
                    f"{m['before']:.4f} to {m['after']:.4f} (score={score:.2f}). "
                    f"Review handle_outliers params."
                )
            elif name == "row_count_preservation":
                lines.append(
                    f"- ROW LOSS detected: {m.get('rows_lost', 0)} rows lost "
                    f"(loss_ratio={m.get('loss_ratio', 0):.4f}, score={score:.2f}). "
                    f"Avoid aggressive deduplication or row-dropping."
                )

    # Note: type_consistency is informational only — no tool can fix it yet,
    # so we do NOT add it to feedback (it would trigger a useless round).

    cm = diagnostics.get("column_level_missing", {})
    worsened = cm.get("columns_worsened", 0)
    if worsened > 0:
        top_bad = cm.get("top_worsened", [])
        col_names = [c["column"] for c in top_bad]
        lines.append(
            f"- {worsened} columns have HIGHER null_ratio after cleaning: "
            f"{col_names}. Add these to skip_columns in handle_missing."
        )

    if not lines:
        return None

    return "Remaining issues from previous round:\n" + "\n".join(lines)


def run_two_stage(
    dataset_path: str,
    run_root: str,
    *,
    dry_run: bool = False,
    include_stage2_profiling: bool = False,
    planner_mode: Optional[str] = None,
    review_plan: bool = False,
    plan_review_callback: Optional[Callable] = None,
    max_rounds: int = 1,
    preset_plan: Optional[Dict[str, Any]] = None,
    intent: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Single source of truth for running the two-stage pipeline.

    Args:
        planner_mode: "llm" for LLM-driven, "rule" for rule-based.
                      None reads from PLANNER_MODE env var (default: "rule").
        review_plan: If True, pause for human review after plan generation.
        plan_review_callback: Custom review function (e.g. for Streamlit).
                              If None and review_plan=True, uses CLI review.
        intent: Optional TB3 intent payload (ECOSYSTEM_INTEGRATION_PLAN.md
            附录 U.2) — merged into the internally-built intent dict.
            `dataset_path` is always overwritten with the post-ingest CSV
            path regardless of what the caller passed (附录 Q.4.1); callers
            must not assume the value they sent comes back unchanged.

    Returns a summary dict that both CLI and Streamlit can use.
    """
    dataset_path = str(dataset_path)
    run_root_path = Path(run_root)

    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # Auto-convert Excel to CSV before entering the pipeline
    dataset_path = ingest_dataset(
        dataset_path,
        output_dir=str(run_root_path / "ingested"),
    )

    run_dir_1 = str(run_root_path / "stage1")
    run_dir_2 = str(run_root_path / "stage2")
    Path(run_dir_1).mkdir(parents=True, exist_ok=True)
    Path(run_dir_2).mkdir(parents=True, exist_ok=True)

    # Wire dependencies
    mcp = MCPClient()
    executor = PlanExecutor(mcp_client=mcp)
    skill_registry = SkillRegistry.load_default()

    # Resolve planner mode
    mode = planner_mode or os.getenv("PLANNER_MODE", "rule")
    if mode == "llm":
        from agent.llm_planner import LLMPlanner
        planner = LLMPlanner(skill_registry)
    else:
        planner = CleaningPlanner(skill_registry)

    # 附录 U.2: caller-supplied intent (TB3) is merged in, but dataset_path
    # is always the post-ingest CSV path — never what the caller sent
    # (附录 Q.4.1, now written into the frozen contract).
    intent = {**(intent or {}), "dataset_path": dataset_path}
    intent.setdefault("detected_issues", [])

    # -------------------------
    # Stage 1: profile only
    # -------------------------
    plan1 = {
        "intent": intent,
        "steps": [
            {
                "step_id": "profile",
                "mcp_tool": "profile_dataset",
                "inputs": {"dataset_ref": "current"},
                "params": {},
                "effects": {"produces_new_dataset_version": False, "produces_diff": False},
                "guards": {},
            }
        ],
    }

    run_log_1 = executor.execute(
        plan=plan1, initial_dataset_path=dataset_path, run_dir=run_dir_1, initial_run_root=str(
            run_root_path)
    )
    (run_root_path / "run_log_stage1.json").write_text(
        json.dumps(run_log_1, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


    profiling_container = run_log_1.get(
        "profile") or run_log_1.get("outputs_index") or {}

    # ✅ unwrap
    profiling_report = profiling_container.get(
        "profile") if isinstance(profiling_container, dict) else None
    if not profiling_report:
        profiling_report = profiling_container  # fallback: old format

    if not profiling_report:
        raise RuntimeError("Stage1 did not produce profiling_report.")

    row_tracker = RowTracker(dataset_path)
    executor = PlanExecutor(mcp_client=mcp, row_tracker=row_tracker)

    # Constraint contract "2": the key's presence turns enforcement on.
    enforcer = None
    if has_constraints(intent):
        block = validate_constraints(intent, list(read_raw(dataset_path).columns))
        roles = {c["name"]: c.get("role")
                 for c in (intent.get("analysis") or {}).get("resolved_columns") or []
                 if isinstance(c, dict) and isinstance(c.get("name"), str)}
        enforcer = Enforcer(block, dataset_path, str(run_root_path / "constraints"), roles,
                            intent.get("glossary"))
        executor = PlanExecutor(mcp_client=mcp, enforcer=enforcer, row_tracker=row_tracker)

    # -------------------------
    # Stage 2: build + execute (with multi-round feedback loop)
    # -------------------------
    global_constraints = DEFAULT_GLOBAL_CONSTRAINTS

    current_dataset_path = dataset_path
    current_profiling = profiling_report
    feedback = None
    total_rounds = 0

    for round_num in range(1, max_rounds + 1):
        total_rounds = round_num
        round_suffix = "" if round_num == 1 else f"_r{round_num}"
        cur_run_dir_2 = str(run_root_path / f"stage2{round_suffix}")
        Path(cur_run_dir_2).mkdir(parents=True, exist_ok=True)

        build_kwargs = dict(
            dataset_path=current_dataset_path,
            profiling_report=current_profiling,
            intent=intent,
            global_constraints=global_constraints,
            artifacts_base_dir=cur_run_dir_2,
            include_profiling_step=include_stage2_profiling,
        )
        used_preset = preset_plan is not None and round_num == 1
        if mode == "llm":
            planner.due_repairs = enforcer.due_repairs() if enforcer else []
        if used_preset:
            # Use the caller-supplied plan as-is (MAEDA get_cleaning_plan → clean_dataset flow)
            plan2 = preset_plan
        elif feedback and hasattr(planner, "build_plan"):
            # LLMPlanner supports feedback kwarg; rule-based ignores it
            try:
                plan2 = planner.build_plan(**build_kwargs, feedback=feedback)
            except TypeError:
                plan2 = planner.build_plan(**build_kwargs)
        else:
            plan2 = planner.build_plan(**build_kwargs)

        # 附录 D C3 / F2: LLMPlanner silently falls back to the rule planner
        # on any exception (agent/llm_planner.py), and used to leave no trace
        # of that in the MCP response at all. planner_mode_used/
        # planner_fallback_reason are set on plan2 by LLMPlanner itself when
        # it runs; a preset plan or the plain rule planner never claims to
        # have run the LLM, so "requested mode" is the honest default.
        if used_preset:
            planner_mode_used = "preset"
            planner_fallback_reason = None
        else:
            planner_mode_used = plan2.get("planner_mode_used", mode)
            planner_fallback_reason = plan2.get("planner_fallback_reason")

        # --- Human-in-the-Loop plan review (first round only) ---
        if review_plan and not dry_run and round_num == 1:
            if plan_review_callback is not None:
                plan2 = plan_review_callback(plan2)
            else:
                plan2 = cli_review_plan(plan2)

        # Before the plan file is written (the changelog and a dry run read
        # it) and after any review edits.
        normalize_plan(plan2)

        plan2_path = Path(run_root_path) / f"plan_stage2{round_suffix}.json"
        plan2_path.write_text(
            json.dumps(plan2, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if dry_run:
            return {
                "run_root": str(run_root_path),
                "stage1_run_dir": run_log_1.get("run_dir", run_dir_1),
                "stage2_run_dir": cur_run_dir_2,
                "dry_run": True,
                "plan_stage2_path": str(plan2_path),
                "final_dataset_path": "",
                "final_report_path": "",
                "run_log_stage1_path": str(run_root_path / "run_log_stage1.json"),
                "run_log_stage2_path": "",
                "profiling_report_summary": {
                    "row_count": profiling_report.get("row_count") if isinstance(profiling_report, dict) else None,
                    "column_count": profiling_report.get("column_count") if isinstance(profiling_report, dict) else None,
                    "issues_detected": profiling_report.get("issues_detected") if isinstance(profiling_report, dict) else None,
                    "duplicates": profiling_report.get("duplicates") if isinstance(profiling_report, dict) else None,
                    "outliers": profiling_report.get("outliers") if isinstance(profiling_report, dict) else None,
                },
                "profiling_report_path": str(Path(run_dir_1) / "reports" / "step_01_profile.json"),
                "plan2_steps_count": len((plan2 or {}).get("steps", [])),
            }

        run_log_2 = executor.execute(
            plan=plan2,
            initial_dataset_path=current_dataset_path,
            run_dir=cur_run_dir_2,
            initial_run_root=str(run_root_path),
        )
        run_log_path = run_root_path / f"run_log_stage2{round_suffix}.json"
        run_log_path.write_text(
            json.dumps(run_log_2, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        final_dataset_path = _resolve_final_dataset_path(
            run_log_2, cur_run_dir_2) or ""

        final_report_path = str(
            Path(cur_run_dir_2) / "reports" / "final_report.json")
        if not Path(final_report_path).exists():
            final_report_path = ""

        # ---- Scorecard + changelog ----
        mcp_post = MCPClient()

        mcp_post.call_tool(
            tool_name="profile_after",
            inputs={"dataset_path": final_dataset_path,
                    "run_dir": cur_run_dir_2},
            params={"run_dir": cur_run_dir_2},
        )

        before_profile_path = str(
            Path(run_dir_1) / "reports" / "step_01_profile.json")
        after_profile_path = str(
            Path(cur_run_dir_2) / "reports" / "profile_after.json")

        scorecard_result = mcp_post.call_tool(
            tool_name="generate_scorecard",
            inputs={"run_dir": cur_run_dir_2},
            params={
                "run_dir": cur_run_dir_2,
                "before_profile_path": before_profile_path,
                "after_profile_path": after_profile_path,
            },
        )

        mcp_post.call_tool(
            tool_name="generate_changelog",
            inputs={"run_dir": cur_run_dir_2},
            params={
                "run_dir": cur_run_dir_2,
                "plan_path": str(plan2_path),
                "run_log_path": str(run_log_path),
            },
        )

        # ---- Check if another round is needed ----
        if round_num < max_rounds:
            scorecard_path = Path(cur_run_dir_2) / "reports" / "scorecard.json"
            if scorecard_path.exists():
                scorecard_data = json.loads(
                    scorecard_path.read_text(encoding="utf-8"))
                feedback = _build_feedback(scorecard_data)
                if feedback:
                    # Re-profile the cleaned dataset for the next round
                    current_dataset_path = final_dataset_path
                    current_profiling = json.loads(
                        Path(after_profile_path).read_text(encoding="utf-8"))
                    continue
            # No actionable feedback — stop early
            break

    # Use the last round's directories for manifest
    run_dir_2 = cur_run_dir_2  # noqa: F841 — reassign for manifest

    constraint_enforcement = None
    if enforcer:
        enforcer.verify_output(final_dataset_path or dataset_path)
        constraint_enforcement = enforcer.report()

    row_map = row_tracker.write(final_dataset_path or dataset_path,
                                run_root_path / "row_map.json")

    manifest_path = _write_manifest(
        run_root_path=run_root_path,
        run_dir_1=run_dir_1,
        run_dir_2=cur_run_dir_2,
        plan2_path=plan2_path,
        run_log_1_path=(run_root_path / "run_log_stage1.json"),
        run_log_2_path=run_log_path,
        final_dataset_path=final_dataset_path,
        final_report_path=final_report_path,
    )

    needs_review_events = [
        e for e in (run_log_2.get("events") or [])
        if isinstance(e, dict) and e.get("type") == "needs_review"
    ]

    return {
        "run_root": str(run_root_path),
        "stage1_run_dir": run_dir_1,
        "stage2_run_dir": cur_run_dir_2,

        "final_dataset_path": final_dataset_path,
        "final_report_path": final_report_path,

        "plan2_steps_count": len((plan2 or {}).get("steps", [])),
        "needs_review_count": len(needs_review_events),
        "total_rounds": total_rounds,

        # 附录 D C3: the actual plan object + which planner really produced
        # it, for the MCP layer to build a top-level execution_plan field
        # from (#17's target state, parallel to executed_steps/changes_summary).
        "plan2": plan2,
        "row_map": row_map,
        **({"constraint_enforcement": constraint_enforcement} if enforcer else {}),
        "planner_mode_requested": mode,
        "planner_mode_used": planner_mode_used,
        "planner_fallback_reason": planner_fallback_reason,

        "profiling_report_summary": {
            "row_count": profiling_report.get("row_count") if isinstance(profiling_report, dict) else None,
            "column_count": profiling_report.get("column_count") if isinstance(profiling_report, dict) else None,
            "issues_detected": profiling_report.get("issues_detected") if isinstance(profiling_report, dict) else None,
            "duplicates": profiling_report.get("duplicates") if isinstance(profiling_report, dict) else None,
            "outliers": profiling_report.get("outliers") if isinstance(profiling_report, dict) else None,
        },

        "manifest_path": manifest_path,
        "run_log_stage2_path": str(run_log_path),
    }
