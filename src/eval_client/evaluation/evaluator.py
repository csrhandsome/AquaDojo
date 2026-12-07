"""AquaDojo 5-Dimension Benchmark Evaluator & HDF5 Trajectory Collector."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.controller_manager.pid_3dof import PID3DOFController
from env.environment.underwater_env import UnderwaterNavEnv
from env.planner_manager.astar_3d import plan_path_3d
from src.data_collection.hdf5_writer import AquaDojoHDF5Writer
from src.eval_client.adapters.registry import create_adapter
from task.AquaDojo.tasks.registry import get_task, list_tasks


def _plan_multi_waypoint_path(inst_cfg: dict[str, Any]) -> list[list[float]]:
    """Plan collision-free 3D A* path across all task waypoints."""
    obstacles = inst_cfg.get("obstacles", [])
    curr = inst_cfg["start_pos"]
    planned: list[list[float]] = []
    for wp in inst_cfg.get("waypoints", [inst_cfg["goal_pos"]]):
        seg = plan_path_3d(curr, wp, obstacles=obstacles)
        planned.extend(seg)
        curr = wp
    return planned


def run_aquadojo_suite(
    benchmark_cfg_path: str | Path = "configs/benchmark/aquadojo_eval.yml",
    task_names: list[str] | None = None,
    seeds: list[int] | None = None,
    adapter_override: str | None = None,
    collect_hdf5: bool = False,
    hdf5_dir: str | Path | None = None,
    use_expert_planner: bool = False,
) -> dict[str, Any]:
    """Run AquaDojo evaluation or expert HDF5 collection across tasks and seeds."""
    with open(benchmark_cfg_path, encoding="utf-8") as f:
        bench_cfg = yaml.safe_load(f) or {}

    env_cfg = bench_cfg.get("env", {})
    dataset_cfg = bench_cfg.get("dataset", {})
    adapter_cfg = dict(bench_cfg.get("adapter", {}))
    if adapter_override:
        adapter_cfg["type"] = adapter_override

    selected_tasks = task_names or list_tasks()
    selected_seeds = seeds or list(range(int(dataset_cfg.get("smoke_seeds_per_task", 5))))
    out_root = Path(hdf5_dir or dataset_cfg.get("output_dir", "datasets/aquadojo_v1"))

    env = UnderwaterNavEnv(
        sim_cfg_path=env_cfg.get("sim_config", "configs/sim/sim_config.yml"),
        robot_cfg_path=env_cfg.get("robot_config", "configs/robot/rov_3dof.yml"),
        camera_cfg_path=env_cfg.get("camera_config", "configs/camera/camera_config.yml"),
        backend=env_cfg.get("backend", "auto"),
    )

    adapter = PID3DOFController() if use_expert_planner else create_adapter(adapter_cfg)
    adapter.connect()

    writer = AquaDojoHDF5Writer(
        compression=str(dataset_cfg.get("compression", "gzip")),
        compression_opts=int(dataset_cfg.get("compression_opts", 4)),
    )

    episode_rows: list[dict[str, Any]] = []
    episode_counter = 0

    try:
        for task_name in selected_tasks:
            task_gen = get_task(task_name)
            for seed in selected_seeds:
                inst = task_gen.generate(seed)
                inst_cfg = inst.to_env_config()
                if use_expert_planner:
                    inst_cfg["planned_waypoints"] = _plan_multi_waypoint_path(inst_cfg)

                obs = env.reset(inst)
                adapter.reset(episode_meta=inst_cfg)

                if collect_hdf5:
                    writer.start_episode(
                        {
                            "task_id": inst.task_id,
                            "task_name": inst.task_name,
                            "dimension": inst.dimension,
                            "scene_id": inst.scene_id,
                            "seed": seed,
                            "backend": env.backend,
                            "language_instruction": inst.language_instruction,
                            "start_pose": inst.start_pos,
                            "goal_pose": inst.goal_pos,
                            "environment_config": {
                                "turbidity": inst.turbidity,
                                "light_intensity": inst.light_intensity,
                                "current_mps": inst.current_mps,
                                "variable_current": inst.variable_current,
                            },
                        }
                    )

                done = False
                info: dict[str, Any] = {}
                control_effort = 0.0
                t_sim = 0.0

                while not done:
                    action = adapter.predict(obs)
                    control_effort += float(np.sum(np.square(action))) * env.control_dt
                    step_res = env.step(action)
                    if collect_hdf5:
                        writer.record_step(
                            obs=obs,
                            action=action,
                            applied_wrench=step_res.info["applied_wrench"],
                            timestamp=t_sim,
                            reward=step_res.reward,
                            done=step_res.done,
                        )
                    obs = step_res.obs
                    done = step_res.done
                    info = step_res.info
                    t_sim += env.control_dt

                episode_counter += 1
                success = bool(info.get("success", False))
                row = {
                    "task_id": inst.task_id,
                    "task_name": inst.task_name,
                    "dimension": inst.dimension,
                    "scene_id": inst.scene_id,
                    "seed": seed,
                    "success": success,
                    "spl": float(info.get("spl", 0.0)),
                    "task_progress": float(info.get("task_progress", 0.0)),
                    "collision": int(info.get("collision_count", 0)) > 0,
                    "final_distance": float(info.get("goal_distance_m", 0.0)),
                    "control_effort": control_effort,
                }
                if collect_hdf5:
                    h5_file = out_root / f"episode_{episode_counter:06d}.hdf5"
                    if h5_file.exists():
                        raise FileExistsError(f"Refusing to overwrite existing episode: {h5_file}")
                    writer.save(h5_file, success=success)
                    row["hdf5_path"] = str(h5_file)

                episode_rows.append(row)
    finally:
        adapter.close()

    # Aggregate per capability dimension
    dimensions = bench_cfg.get("eval", {}).get(
        "dimensions", ["basic", "avoidance", "grounding", "long_horizon", "robustness"]
    )
    dim_scores: dict[str, dict[str, float]] = {}
    for dim in dimensions:
        rows = [r for r in episode_rows if r["dimension"] == dim]
        if not rows:
            continue
        dim_scores[dim] = {
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "spl": float(np.mean([r["spl"] for r in rows])),
            "task_progress": float(np.mean([r["task_progress"] for r in rows])),
            "collision_rate": float(np.mean([r["collision"] for r in rows])),
            "final_distance": float(np.mean([r["final_distance"] for r in rows])),
            "control_effort": float(np.mean([r["control_effort"] for r in rows])),
        }

    overall = {}
    if dim_scores:
        for key in ("success_rate", "spl", "task_progress", "collision_rate", "final_distance", "control_effort"):
            overall[key] = float(np.mean([d[key] for d in dim_scores.values()]))

    report = {
        "benchmark_name": bench_cfg.get("benchmark_name", "AquaDojo-v1"),
        "backend": env.backend,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_episodes": len(episode_rows),
        "dimension_scores": dim_scores,
        "overall_score": overall,
        "episodes": episode_rows,
    }

    Path("eval_result").mkdir(parents=True, exist_ok=True)
    Path("eval_result/aquadojo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
