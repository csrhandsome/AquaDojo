"""Collect AquaDojo VOA HDF5 dataset using 3D A* Planner + PID 3-DOF Controller."""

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
    parser = argparse.ArgumentParser(description="Collect AquaDojo HDF5 VOA dataset.")
    parser.add_argument("--split", choices=("smoke", "train", "test"), default="smoke")
    parser.add_argument("--seeds", type=int, default=None, help="Override the number of seeds per task")
    parser.add_argument("--tasks", default="", help="Comma-separated task names (default: all 20)")
    parser.add_argument("--out-dir", default="datasets/aquadojo_v1", help="Output HDF5 directory")
    args = parser.parse_args()
    first_seed, default_count = {"smoke": (0, 5), "train": (0, 50), "test": (1000, 20)}[args.split]
    count = default_count if args.seeds is None else args.seeds
    if count <= 0 or (args.split in {"smoke", "train"} and first_seed + count > 1000):
        parser.error("Seed count must be positive and training seeds must remain below 1000")

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] or list_tasks()
    report = run_aquadojo_suite(
        task_names=task_list,
        seeds=list(range(first_seed, first_seed + count)),
        collect_hdf5=True,
        hdf5_dir=args.out_dir,
        use_expert_planner=True,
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
