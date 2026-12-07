"""Experimental T05 MuJoCo + Abyssal Garden closed-loop environment."""
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np

from env.backends.abyssal_renderer import AbyssalRenderer
from env.backends.mujoco_physics import MujocoPhysics
from env.environment.underwater_env import StepResult
from src.eval_client.adapters.base import UnderwaterObservation
from task.AquaDojo.tasks.registry import get_task


class MujocoAbyssalEnv:
    """Fixed-step environment; task objects use spherical collision proxies."""
    backend = 'mujoco_abyssal'
    physics_dt = .01
    decimation = 5
    control_dt = .05

    def __init__(self, width=640, height=360, chrome='google-chrome', renderer_factory=AbyssalRenderer):
        self.width, self.height, self.chrome = width, height, chrome
        self.renderer_factory = renderer_factory
        self.renderer = None

    def reset(self, task='avoid_single_rock', seed=0):
        if task != 'avoid_single_rock':
            raise ValueError('The Abyssal Garden adapter currently supports T05 only')
        self.close()
        inst = copy.deepcopy(get_task(task).generate(seed))
        offset = np.array([-10., -inst.start_pos[1], 7.9])
        def shifted(p): return (np.asarray(p) + offset).tolist()
        inst.start_pos, inst.goal_pos = shifted(inst.start_pos), shifted(inst.goal_pos)
        inst.waypoints = [shifted(p) for p in inst.waypoints]
        inst.objects = [dataclasses.replace(o, pos=shifted(o.pos)) for o in inst.objects]
        inst.scene_id = 'abyssal_garden_full'
        self.instance = inst
        terrain = Path(__file__).resolve().parents[2] / "assets/scenes/abyssal_garden/full_terrain.density"
        self.physics = MujocoPhysics(inst, terrain_path=terrain)
        self.renderer = self.renderer_factory(inst, width=self.width, height=self.height, chrome=self.chrome)
        self.count = self.collisions = 0
        self.terrain_collisions = self.object_collisions = 0
        self.path_length = 0.
        self.initial_distance = float(np.linalg.norm(np.asarray(inst.goal_pos)-inst.start_pos))
        self.reached = 0
        return self._observation()

    def _observation(self):
        state = self.physics.state()
        rgb = self.renderer.render(state, self.physics.data.time)
        return UnderwaterObservation(vision={'front_rgb': {'color': rgb}}, state=state,
            instruction=self.instance.language_instruction, goal_pos=np.asarray(self.instance.goal_pos, dtype=np.float32),
            extra_info={'task_id': self.instance.task_id, 'seed': self.instance.seed, 'scene_id': self.instance.scene_id})

    def step(self, action):
        action = np.asarray(action, dtype=float).reshape(3)
        if not np.all(np.isfinite(action)): raise ValueError('Action must be finite')
        action = np.clip(action, -1, 1)
        wrench = np.array([80*action[0], 0, 60*action[1], 0, 0, 20*action[2]], dtype=np.float32)
        contacts = set()
        for _ in range(self.decimation):
            old = self.physics.state()[:3]
            contacts.update(self.physics.step(wrench))
            self.path_length += float(np.linalg.norm(self.physics.state()[:3]-old))
        contact = bool(contacts)
        self.collisions += int(contact)
        self.terrain_collisions += int("terrain" in contacts)
        self.object_collisions += int("task_object" in contacts)
        self.count += 1
        obs = self._observation()
        # The generated intermediate waypoint is guidance, not a mandatory checkpoint for T05.
        distance = float(np.linalg.norm(obs.state[:3]-self.instance.goal_pos))
        success = distance <= self.instance.goal_tolerance_m and self.collisions == 0
        bounds = self.physics.terrain_bounds
        outside = bool(np.any(obs.state[:3] < bounds[0]) or np.any(obs.state[:3] > bounds[1]))
        done = success or outside or self.count >= self.instance.max_steps
        return StepResult(obs, 10. if success else -.05*distance - float(contact), done,
            {'success': success, 'goal_distance_m': distance, 'collision_count': self.collisions,
             'spl': self.initial_distance/max(self.initial_distance, self.path_length) if success else 0.,
             'task_progress': float(success), 'applied_wrench': wrench, 'step': self.count,
             'terrain_collision_steps': self.terrain_collisions, 'object_collision_steps': self.object_collisions,
             'outside_terrain_bounds': outside})

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
