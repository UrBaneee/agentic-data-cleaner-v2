# cli/main.py
import os
import json
import argparse
from pathlib import Path

from agent.runner import run_two_stage


def main():
    parser = argparse.ArgumentParser(
        description="Agentic Data Cleaner (two-stage)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="demo_data/crm_export_dirty.csv",
        help="Dataset path — supports .csv, .xlsx, .xls, .tsv, .json, .jsonl, .parquet",
    )
    parser.add_argument(
        "--run-root",
        type=str,
        default="artifacts/runs/run_two_stage_001",
        help="Run root dir",
    )
    parser.add_argument(
        "--planner",
        type=str,
        choices=["llm", "rule"],
        default=None,
        help="Planner mode: 'llm' for LLM-driven, 'rule' for rule-based. "
             "Default: from PLANNER_MODE env var or 'rule'.",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Enable human-in-the-loop plan review before execution.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=1,
        help="Maximum cleaning rounds (auto-feedback loop). Default: 1.",
    )
    args = parser.parse_args()

    dataset_path = args.dataset
    run_root = args.run_root

    # Safety check
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # ✅ SINGLE ENTRYPOINT
    summary = run_two_stage(
        dataset_path=dataset_path,
        run_root=run_root,
        planner_mode=args.planner,
        review_plan=args.review,
        max_rounds=args.max_rounds,
    )

    print("✅ two-stage done")

    pretty = {
        "manifest_path": summary.get("manifest_path"),
        "final_dataset_path": summary.get("final_dataset_path"),
        "final_report_path": summary.get("final_report_path"),
        "plan2_steps_count": summary.get("plan2_steps_count"),
        "needs_review_count": summary.get("needs_review_count"),
        "total_rounds": summary.get("total_rounds"),
        "profiling_report_summary": summary.get("profiling_report_summary"),
    }

    print(json.dumps(pretty, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
