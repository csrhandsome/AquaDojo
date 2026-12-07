"""Render a side-by-side AquaDojo demo MP4 (front_rgb + top-down trajectory map) in project root."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.controller_manager.pid_3dof import PID3DOFController
from env.environment.underwater_env import UnderwaterNavEnv
from src.eval_client.evaluation.evaluator import _plan_multi_waypoint_path
from task.AquaDojo.tasks.registry import get_task


def _draw_topdown_panel(
    width: int,
    height: int,
    inst_cfg: dict,
    trajectory: list[np.ndarray],
    rov_state: np.ndarray,
    action: np.ndarray,
    step_idx: int,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (12, 30, 44))
    draw = ImageDraw.Draw(img)

    # Map world X in [-1, 11], Y in [-4, 4] to pixel coords
    def to_px(xy: list[float] | np.ndarray) -> tuple[int, int]:
        px = int(((float(xy[0]) + 1.5) / 13.0) * (width - 20) + 10)
        py = int(((4.0 - float(xy[1])) / 8.0) * (height - 40) + 30)
        return px, py

    # Obstacles
    for obs in inst_cfg.get("obstacles", []):
        cx, cy = to_px(obs["pos"])
        r = max(4, int(float(obs.get("radius", 0.5)) * 20))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(180, 90, 65), outline=(230, 140, 110))

    # Goal
    gx, gy = to_px(inst_cfg["goal_pos"])
    draw.ellipse((gx - 7, gy - 7, gx + 7, gy + 7), fill=(255, 205, 45), outline=(255, 255, 255))

    # Trajectory trace
    if len(trajectory) >= 2:
        pts = [to_px(p) for p in trajectory]
        draw.line(pts, fill=(75, 220, 255), width=2)

    # ROV position + heading arrow
    rx, ry = to_px(rov_state[:3])
    qw, qx, qy, qz = [float(v) for v in rov_state[3:7]]
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    hx = rx + int(14 * math.cos(yaw))
    hy = ry - int(14 * math.sin(yaw))
    draw.ellipse((rx - 5, ry - 5, rx + 5, ry + 5), fill=(80, 255, 140))
    draw.line([(rx, ry), (hx, hy)], fill=(255, 255, 255), width=2)

    # HUD text
    draw.text(
        (8, 6),
        f"{inst_cfg['task_id']} {inst_cfg['task_name']} | step {step_idx}",
        fill=(220, 240, 255),
    )
    draw.text(
        (8, height - 18),
        f"act=[{action[0]:+.2f}, {action[1]:+.2f}, {action[2]:+.2f}]",
        fill=(160, 225, 255),
    )
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    out_mp4 = ROOT_DIR / "aquadojo_demo.mp4"
    env = UnderwaterNavEnv(backend="dryrun")
    controller = PID3DOFController()
    controller.connect()

    demo_tasks = [
        ("navigate_coral_field", 42),
        ("pass_narrow_gap", 7),
        ("visit_two_waypoints", 12),
    ]

    frames: list[np.ndarray] = []
    for task_name, seed in demo_tasks:
        inst = get_task(task_name).generate(seed)
        inst_cfg = inst.to_env_config()
        inst_cfg["planned_waypoints"] = _plan_multi_waypoint_path(inst_cfg)

        obs = env.reset(inst)
        controller.reset(episode_meta=inst_cfg)
        traj = [obs.state[:3].copy()]
        done = False
        step_idx = 0

        while not done:
            action = controller.predict(obs)
            step_res = env.step(action)
            obs = step_res.obs
            done = step_res.done
            step_idx += 1
            traj.append(obs.state[:3].copy())

            front = np.asarray(
                Image.fromarray(obs.vision["front_rgb"]["color"]).resize((320, 240), Image.BILINEAR),
                dtype=np.uint8,
            )
            topdown = _draw_topdown_panel(320, 240, inst_cfg, traj, obs.state, action, step_idx)
            frames.append(np.concatenate([front, topdown], axis=1))

    imageio.mimsave(out_mp4, frames, fps=20, codec="libx264")
    print(f"Saved demo video: {out_mp4} ({len(frames)} frames, {len(frames) / 20.0:.1f}s)")


if __name__ == "__main__":
    main()
