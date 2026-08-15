# mcp_server/tools/generate_changelog.py
from __future__ import annotations
from typing import Any, Dict, Optional, List
from pathlib import Path
import json


def run(
    params: Optional[Dict[str, Any]] = None,
    run_dir: Optional[str] = None,
    inputs: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> Dict[str, Any]:
    params = params or {}
    inputs = inputs or {}
    rd = run_dir or params.get("run_dir") or inputs.get("run_dir")
    if not rd:
        raise ValueError("generate_changelog missing run_dir")

    plan_path = params.get("plan_path")
    run_log_path = params.get("run_log_path")

    if not plan_path or not Path(plan_path).exists():
        raise FileNotFoundError(f"plan_path not found: {plan_path}")
    if not run_log_path or not Path(run_log_path).exists():
        raise FileNotFoundError(f"run_log_path not found: {run_log_path}")

    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    run_log = json.loads(Path(run_log_path).read_text(encoding="utf-8"))

    # status lookup
    status_map = {}
    for s in (run_log.get("steps") or []):
        if isinstance(s, dict) and s.get("step_id"):
            status_map[s["step_id"]] = s

    # diffs list
    diffs = run_log.get("diffs") or []
    diff_map = {}
    for d in diffs:
        if isinstance(d, dict) and d.get("step_id") and d.get("diff_path"):
            diff_map[d["step_id"]] = d["diff_path"]

    # dataset versions
    versions = run_log.get("dataset_versions") or []
    out_versions = [
        {"version": v.get("version"), "alias": v.get("alias"),
         "path": v.get("path"), "step_id": v.get("step_id")}
        for v in versions if isinstance(v, dict)
    ]

    entries: List[Dict[str, Any]] = []
    for step in (plan.get("steps") or []):
        if not isinstance(step, dict):
            continue
        step_id = step.get("step_id")
        decision = step.get("decision") or {}
        effects = step.get("effects") or {}

        entry = {
            "step_id": step_id,
            "mcp_tool": step.get("mcp_tool"),
            "skill_name": step.get("skill_name"),
            "depends_on": step.get("depends_on") or [],
            "dataset_ref_in": (step.get("inputs") or {}).get("dataset_ref"),
            "dataset_ref_out": effects.get("new_dataset_ref"),
            "mutates_dataset": bool(effects.get("mutates_dataset")),
            "produces_diff": bool(effects.get("produces_diff")),
            "diff_path": diff_map.get(step_id),
            "decision": {
                "risk_level": decision.get("risk_level"),
                "confidence": decision.get("confidence"),
                "why": decision.get("why"),
                "signals": decision.get("signals"),
                "evidence": decision.get("evidence"),
            },
            "execution": status_map.get(step_id, {}),
        }
        entries.append(entry)

    payload = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "plan_id": plan.get("plan_id"),
        "plan_path": str(plan_path),
        "run_log_path": str(run_log_path),
        "final_dataset_path": run_log.get("current_dataset_path"),
        "dataset_versions": out_versions,
        "steps": entries,
    }

    out_path = Path(rd) / "reports" / "changelog.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"changelog_path": str(out_path)}
