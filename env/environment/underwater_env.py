"""AquaDojo Underwater Navigation Environment (Isaac Sim / DryRun dual backend).

- Physics step: 100 Hz (`dt = 0.01`)
- Control & RGB capture: 20 Hz (`decimation = 5`)
- Action: 3-DOF normalized thruster command `[u_surge, u_heave, u_yaw]` in `[-1, 1]`
- Applied Wrench: `[Fx, 0, Fz, 0, 0, Tz]` in N / N·m
- State: 13-D `[pos(3), quat_wxyz(4), lin_vel(3), ang_vel(3)]`
- Camera: `front_rgb`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.camera_manager.oceansim_bridge import OceanSimOptics
from src.eval_client.adapters.base import UnderwaterObservation
from task.AquaDojo.tasks.base_task import TaskInstance
from task.AquaDojo.tasks.registry import get_task


@dataclass
class StepResult:
    """Output of one 20 Hz control step."""

    obs: UnderwaterObservation
    reward: float
    done: bool
    info: dict[str, Any]


def _yaw_to_quat(yaw: float) -> np.ndarray:
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float32)


def _quat_to_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = [float(v) for v in q]
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class UnderwaterNavEnv:
    """3-DOF ROV underwater navigation environment supporting `env.reset(task=..., seed=...)`."""

    def __init__(
        self,
        sim_cfg_path: str | Path = "configs/sim/sim_config.yml",
        robot_cfg_path: str | Path = "configs/robot/rov_3dof.yml",
        camera_cfg_path: str | Path = "configs/camera/camera_config.yml",
        backend: str = "auto",
    ) -> None:
        self.sim_cfg = self._load_yaml(sim_cfg_path)
        self.robot_cfg = self._load_yaml(robot_cfg_path)
        self.camera_cfg = self._load_yaml(camera_cfg_path)

        self.physics_dt = float(self.sim_cfg.get("dt", 0.01))
        self.decimation = int(self.sim_cfg.get("decimation", 5))
        self.control_dt = self.physics_dt * self.decimation
        self.mass = float(self.robot_cfg.get("mass_kg", 12.5))

        action_spec = self.robot_cfg.get("action_spec", {})
        max_t = action_spec.get("max_thrust_n", {})
        max_tau = action_spec.get("max_torque_nm", {})
        self.fx_max = float(max_t.get("fx_max", 80.0)) if isinstance(max_t, dict) else 80.0
        self.fz_max = float(max_t.get("fz_max", 60.0)) if isinstance(max_t, dict) else 60.0
        self.tz_max = float(max_tau.get("tz_max", 20.0)) if isinstance(max_tau, dict) else 20.0

        cam_res = self.camera_cfg.get("front_rgb", {}).get("camera", {}).get("resolution", [160, 120])
        self.cam_width = int(cam_res[0])
        self.cam_height = int(cam_res[1])

        if backend == "isaacsim":
            raise NotImplementedError("Isaac Sim backend is not implemented; use dryrun only for pipeline tests")
        if backend not in {"auto", "dryrun"}:
            raise ValueError(f"Unknown backend: {backend!r}")
        self.backend = "dryrun"

        self.optics = OceanSimOptics.from_config(self.sim_cfg)
        self.task_instance: TaskInstance | None = None
        self.state = np.zeros(13, dtype=np.float32)
        self.state[3] = 1.0
        self.goal_pos = np.zeros(3, dtype=np.float32)
        self.waypoints: list[np.ndarray] = []
        self.waypoints_reached = 0
        self.base_current_mps = np.zeros(3, dtype=np.float32)
        self.variable_current = False
        self.obstacles: list[tuple[np.ndarray, float]] = []
        self.step_count = 0
        self.max_steps = int(self.sim_cfg.get("max_episode_steps", 400))
        self.goal_tolerance_m = 0.75
        self.collision_count = 0
        self.path_length_m = 0.0
        self.initial_dist_m = 1.0
        self.light_intensity = 1.0

    @staticmethod
    def _load_yaml(path: str | Path) -> dict[str, Any]:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def reset(self, task: str | TaskInstance, seed: int = 0) -> UnderwaterObservation:
        """Reset environment using a task name + seed (AquaDojo / RoboDojo pattern)."""
        if isinstance(task, str):
            inst = get_task(task).generate(seed)
        else:
            inst = task

        self.task_instance = inst
        self.max_steps = inst.max_steps
        self.goal_tolerance_m = inst.goal_tolerance_m

        start = np.asarray(inst.start_pos, dtype=np.float32)
        self.goal_pos = np.asarray(inst.goal_pos, dtype=np.float32)
        self.waypoints = [np.asarray(wp, dtype=np.float32) for wp in inst.waypoints]
        self.waypoints_reached = 0

        self.state = np.zeros(13, dtype=np.float32)
        self.state[:3] = start
        self.state[3:7] = _yaw_to_quat(inst.start_yaw_rad)

        self.obstacles = [
            (np.asarray(obj.pos, dtype=np.float32), float(obj.radius)) for obj in inst.objects if obj.collidable
        ]
        self.base_current_mps = np.asarray(inst.current_mps, dtype=np.float32)
        self.variable_current = inst.variable_current
        self.light_intensity = inst.light_intensity

        atten = list(self.sim_cfg.get("oceansim", {}).get("attenuation_coeff", [0.45, 0.12, 0.08]))
        if inst.light_intensity < 0.5:
            atten = [a * 1.5 for a in atten]
        self.optics = OceanSimOptics.from_config(
            self.sim_cfg,
            overrides={"turbidity": inst.turbidity, "attenuation_coeff": atten},
        )

        self.step_count = 0
        self.collision_count = 0
        self.path_length_m = 0.0
        self.initial_dist_m = max(float(np.linalg.norm(self.goal_pos - start)), 1e-3)
        return self._get_obs()

    def _render_front_rgb(self) -> np.ndarray:
        """Render forward-facing `front_rgb` camera with OceanSim optics."""
        h, w = self.cam_height, self.cam_width
        img = np.zeros((h, w, 3), dtype=np.uint8)
        grad = np.linspace(0.75, 0.25, h, dtype=np.float32).reshape(h, 1, 1) * self.light_intensity
        base = np.array([28.0, 110.0, 145.0], dtype=np.float32).reshape(1, 1, 3)
        img[:] = np.clip(base * grad, 0, 255).astype(np.uint8)

        pos = self.state[:3]
        yaw = _quat_to_yaw(self.state[3:7])
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        # Render visible scene objects (beacons, rocks, corals, containers)
        if self.task_instance is not None:
            for obj in self.task_instance.objects:
                delta = np.asarray(obj.pos, dtype=np.float32) - pos
                x_fwd = cos_y * float(delta[0]) + sin_y * float(delta[1])
                y_left = -sin_y * float(delta[0]) + cos_y * float(delta[1])
                z_up = float(delta[2])
                if x_fwd > 0.2:
                    dist = float(np.linalg.norm(delta))
                    u = int((0.5 - 0.5 * (y_left / x_fwd)) * w)
                    v = int((0.5 - 0.5 * (z_up / x_fwd)) * h)
                    rad = max(2, min(18, int((18.0 * obj.radius * 2.0) / max(dist, 0.5))))
                    if 0 <= u < w and 0 <= v < h:
                        yy, xx = np.ogrid[:h, :w]
                        mask = (xx - u) ** 2 + (yy - v) ** 2 <= rad**2
                        img[mask] = np.asarray(obj.color_rgb, dtype=np.uint8)

        goal_dist = float(np.linalg.norm(self.goal_pos - pos))
        return self.optics.apply(img, range_m=min(goal_dist, 15.0))

    def _get_obs(self) -> UnderwaterObservation:
        rgb = self._render_front_rgb()
        inst = self.task_instance
        return UnderwaterObservation(
            vision={"front_rgb": {"color": rgb}},
            state=self.state.copy(),
            instruction=inst.language_instruction if inst else "",
            goal_pos=self.goal_pos.copy(),
            extra_info={
                "task_id": inst.task_id if inst else "",
                "task_name": inst.task_name if inst else "",
                "scene_id": inst.scene_id if inst else "",
                "seed": inst.seed if inst else 0,
            },
        )

    def action_to_wrench(self, action_3d: np.ndarray) -> np.ndarray:
        """Convert normalized 3D action `[u_surge, u_heave, u_yaw]` to 6D physical wrench."""
        act = np.clip(np.asarray(action_3d, dtype=np.float32).reshape(3), -1.0, 1.0)
        fx = float(act[0]) * self.fx_max
        fz = float(act[1]) * self.fz_max
        tz = float(act[2]) * self.tz_max
        return np.array([fx, 0.0, fz, 0.0, 0.0, tz], dtype=np.float32)

    def step(self, action_3d: np.ndarray) -> StepResult:
        """Execute one 20 Hz control step (5 x 100 Hz physics substeps)."""
        wrench = self.action_to_wrench(action_3d)
        fx, _, fz, _, _, tz = [float(v) for v in wrench]

        pos = self.state[:3].copy()
        yaw = _quat_to_yaw(self.state[3:7])
        vel = self.state[7:10].copy()
        yaw_rate = float(self.state[12])

        default_drag = [2.2, 4.0, 4.0]
        drag_coeff = np.asarray(
            self.sim_cfg.get("physics", {}).get("linear_drag_coeff", default_drag),
            dtype=np.float32,
        )

        collided_this_step = False
        rov_radius = 0.28

        for sub in range(self.decimation):
            t_now = (self.step_count * self.decimation + sub) * self.physics_dt
            current = self.base_current_mps.copy()
            if self.variable_current:
                current[1] += 0.2 * math.sin(1.2 * t_now)

            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            force_world = np.array([cos_y * fx, sin_y * fx, fz], dtype=np.float32)
            rel_vel = vel - current
            drag_force = -drag_coeff * rel_vel * (1.0 + 0.5 * np.abs(rel_vel))

            acc = (force_world + drag_force) / self.mass
            vel = vel + acc * self.physics_dt
            new_pos = pos + vel * self.physics_dt
            self.path_length_m += float(np.linalg.norm(new_pos - pos))
            pos = new_pos

            inertia_z = 0.6
            yaw_acc = (tz - 1.0 * yaw_rate) / inertia_z
            yaw_rate = yaw_rate + yaw_acc * self.physics_dt
            yaw = yaw + yaw_rate * self.physics_dt

            for obs_center, obs_rad in self.obstacles:
                if float(np.linalg.norm(pos - obs_center)) < (obs_rad + rov_radius):
                    collided_this_step = True
                    break

        if collided_this_step:
            self.collision_count += 1

        self.state[:3] = pos
        self.state[3:7] = _yaw_to_quat(yaw)
        self.state[7:10] = vel
        self.state[10:13] = np.array([0.0, 0.0, yaw_rate], dtype=np.float32)
        self.step_count += 1

        if self.waypoints_reached < len(self.waypoints):
            if float(np.linalg.norm(self.waypoints[self.waypoints_reached] - pos)) <= self.goal_tolerance_m:
                self.waypoints_reached += 1

        goal_dist = float(np.linalg.norm(self.goal_pos - pos))
        success = goal_dist <= self.goal_tolerance_m and (
            len(self.waypoints) <= 1 or self.waypoints_reached >= len(self.waypoints)
        )
        done = success or (self.step_count >= self.max_steps)

        spl = (self.initial_dist_m / max(self.path_length_m, self.initial_dist_m)) if success else 0.0
        task_progress = self.waypoints_reached / max(1, len(self.waypoints))
        reward = 10.0 if success else (-0.05 * goal_dist - (1.0 if collided_this_step else 0.0))

        return StepResult(
            obs=self._get_obs(),
            reward=reward,
            done=done,
            info={
                "success": success,
                "goal_distance_m": goal_dist,
                "spl": spl,
                "task_progress": task_progress,
                "collision_count": self.collision_count,
                "applied_wrench": wrench,
                "step": self.step_count,
            },
        )
