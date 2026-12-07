"""Evaluate a policy adapter across all 20 AquaDojo tasks and 5 capability dimensions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.eval_client.evaluation.evaluator import run_aquadojo_suite
from task.AquaDojo.tasks.registry import list_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy on AquaDojo-v1.")
    parser.add_argument("--adapter", default="xpolicy", help="Adapter type (xpolicy | pid_3dof)")
    parser.add_argument("--seeds", type=int, default=5, help="Number of test seeds per task")
    parser.add_argument("--tasks", default="", help="Comma-separated task names (default: all 20)")
    args = parser.parse_args()

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] or list_tasks()
    report = run_aquadojo_suite(
        task_names=task_list,
        seeds=list(range(1000, 1000 + args.seeds)),
        adapter_override=args.adapter,
        collect_hdf5=False,
        use_expert_planner=(args.adapter == "pid_3dof"),
    )
    print(
        json.dumps(
            {
                "total_episodes": report["total_episodes"],
                "overall_score": report["overall_score"],
                "dimension_scores": report["dimension_scores"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
