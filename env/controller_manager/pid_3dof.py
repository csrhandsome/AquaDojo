"""3-DOF Underwater ROV PID Trajectory Tracking Controller."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.eval_client.adapters.base import BaseAdapter, UnderwaterObservation


def _quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class PID3DOFController(BaseAdapter):
    """Expert PID controller outputting 3D normalized thruster commands [u_surge, u_heave, u_yaw]."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        cfg.setdefault("action_dim", 3)
        super().__init__(cfg)
        self.kp_surge = float(cfg.get("kp_surge", 1.1))
        self.kd_surge = float(cfg.get("kd_surge", 0.35))
        self.kp_heave = float(cfg.get("kp_heave", 1.2))
        self.kd_heave = float(cfg.get("kd_heave", 0.35))
        self.kp_yaw = float(cfg.get("kp_yaw", 2.0))
        self.kd_yaw = float(cfg.get("kd_yaw", 0.3))
        self._waypoints: list[np.ndarray] = []
        self._wp_idx = 0

    def connect(self) -> None:
        pass

    def reset(self, episode_meta: dict[str, Any] | None = None) -> None:
        meta = episode_meta or {}
        raw_wps = meta.get("planned_waypoints") or meta.get("waypoints") or []
        self._waypoints = [np.asarray(wp, dtype=np.float32) for wp in raw_wps]
        self._wp_idx = 0

    def predict(self, obs: UnderwaterObservation) -> np.ndarray:
        pos = obs.state[:3]
        qw, qx, qy, qz = [float(v) for v in obs.state[3:7]]
        vel = obs.state[7:10]
        ang_vel = obs.state[10:13]
        yaw = _quat_to_yaw(qw, qx, qy, qz)

        target = obs.goal_pos if obs.goal_pos is not None else pos
        if self._waypoints:
            while self._wp_idx < len(self._waypoints) - 1:
                if float(np.linalg.norm(self._waypoints[self._wp_idx] - pos)) < 0.75:
                    self._wp_idx += 1
                else:
                    break
            target = self._waypoints[self._wp_idx]

        delta = target - pos
        dist_xy = math.hypot(float(delta[0]), float(delta[1]))
        desired_yaw = math.atan2(float(delta[1]), float(delta[0]))
        yaw_err = _wrap_angle(desired_yaw - yaw) if dist_xy > 0.25 else 0.0

        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        fwd_vel = cos_y * float(vel[0]) + sin_y * float(vel[1])
        # Reduce surge when turning sharply so 3-DOF ROV aligns cleanly without wide arcs
        alignment = max(0.0, math.cos(yaw_err))
        u_surge = (self.kp_surge * dist_xy * alignment) - self.kd_surge * fwd_vel
        u_heave = self.kp_heave * float(delta[2]) - self.kd_heave * float(vel[2])
        u_yaw = self.kp_yaw * yaw_err - self.kd_yaw * float(ang_vel[2])

        action = np.array([u_surge, u_heave, u_yaw], dtype=np.float32)
        return np.clip(action, -1.0, 1.0)
