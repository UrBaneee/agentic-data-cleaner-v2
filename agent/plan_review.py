# agent/plan_review.py

from __future__ import annotations

import json
from typing import Any, Dict


def format_plan_summary(plan: Dict[str, Any]) -> str:
    """
    Format a plan into a human-readable summary for review.
    """
    lines = []
    lines.append("=" * 64)
    lines.append("  CLEANING PLAN REVIEW")
    lines.append("=" * 64)

    intent = plan.get("intent", {})
    lines.append(f"  Dataset:  {intent.get('dataset_path', 'unknown')}")
    lines.append(f"  Issues:   {intent.get('detected_issues', [])}")
    lines.append(f"  Source:   {plan.get('plan_notes', 'unknown')}")
    lines.append("")

    steps = plan.get("steps", [])
    lines.append(f"  Steps ({len(steps)} total):")
    lines.append("-" * 64)

    for i, step in enumerate(steps):
        decision = step.get("decision", {})
        effects = step.get("effects", {})

        risk_marker = {
            "high": "[HIGH RISK]",
            "medium": "[MED RISK] ",
            "low": "[LOW RISK] ",
        }.get(decision.get("risk_level", ""), "")

        mutates = "MUTATES" if effects.get("mutates_dataset") or effects.get("produces_new_dataset_version") else "read-only"
        confidence = decision.get("confidence", "?")
        if isinstance(confidence, (int, float)):
            confidence = f"{confidence:.0%}"

        lines.append(
            f"  {i + 1:2d}. {step.get('step_id', '?')}"
        )
        lines.append(
            f"      Tool: {step.get('mcp_tool', '?')}  |  "
            f"{risk_marker}  |  {mutates}  |  confidence={confidence}"
        )
        why = decision.get("why", "")
        if why:
            lines.append(f"      Why: {why}")
        if step.get("depends_on"):
            lines.append(f"      Depends on: {step['depends_on']}")
        lines.append("")

    lines.append("=" * 64)
    return "\n".join(lines)


def cli_review_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    CLI-based human review. Prints summary, asks for confirmation.
    Returns the (possibly modified) plan.
    Raises KeyboardInterrupt if user rejects the plan.
    """
    print("\n" + format_plan_summary(plan))

    while True:
        print("Options:")
        print("  [y] Approve and execute")
        print("  [n] Reject (abort)")
        print("  [s] Skip a step (enter step number to remove)")
        print("  [j] View full plan JSON")
        print("  [e] Edit plan JSON (paste modified JSON)")

        choice = input("Choice: ").strip().lower()

        if choice == "y":
            print("Plan approved.")
            return plan

        elif choice == "n":
            raise KeyboardInterrupt("User rejected the plan.")

        elif choice == "j":
            print(json.dumps(plan, indent=2, ensure_ascii=False))

        elif choice == "s":
            try:
                step_num = int(input("Step number to remove: ").strip())
                if 1 <= step_num <= len(plan["steps"]):
                    removed = plan["steps"].pop(step_num - 1)
                    print(f"Removed step: {removed.get('step_id')}")
                    print(format_plan_summary(plan))
                else:
                    print(
                        f"Invalid step number. Must be 1-{len(plan['steps'])}"
                    )
            except ValueError:
                print("Invalid input. Enter a number.")

        elif choice == "e":
            print(
                "Paste the modified plan JSON "
                "(end with an empty line on its own):"
            )
            lines = []
            while True:
                line = input()
                if not line.strip():
                    break
                lines.append(line)
            try:
                plan = json.loads("\n".join(lines))
                print("Plan updated.")
                print(format_plan_summary(plan))
            except json.JSONDecodeError as e:
                print(f"Invalid JSON: {e}")

        else:
            print("Unknown option. Try again.\n")
