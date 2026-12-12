"""Experimental MuJoCo + Abyssal Garden closed-loop environment."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from env.backends.abyssal_renderer import AbyssalRenderer
from env.backends.mujoco_physics import MujocoPhysics
from env.environment.underwater_env import StepResult
from src.eval_client.adapters.base import UnderwaterObservation
from task.AquaDojo.tasks.registry import get_task
from task.AquaDojo.tasks.stage_monitor import StageMonitor, distance_to_polyline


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

    def reset(self, task='canyon_pilot', seed=0):
        self.close()
        inst = copy.deepcopy(get_task(task).generate(seed))
        self.instance = inst
        terrain = Path(__file__).resolve().parents[2] / "assets/scenes/abyssal_garden/full_terrain.density"
        self.physics = MujocoPhysics(inst, terrain_path=terrain)
        self.renderer = self.renderer_factory(inst, width=self.width, height=self.height, chrome=self.chrome)
        self.count = self.collisions = 0
        self.terrain_collisions = self.object_collisions = self.scene_rock_collisions = self.scene_ship_collisions = 0
        self.scene_prop_collisions = 0
        self.path_length = 0.
        self.initial_distance = float(np.linalg.norm(np.asarray(inst.goal_pos)-inst.start_pos))
        self.reached = 0
        self.pipeline_steps = self.pipeline_near_steps = 0
        self.stage_monitor = StageMonitor(inst.stages)
        initial = self._observation()
        self.initial_target_visible = None
        if hasattr(self.renderer, 'object_visible'):
            indices = ([-2] if inst.task_id == 'T15' else
                       [i for i, obj in enumerate(inst.objects) if obj.name == 'equipment'])
            if len(indices) == 1:
                self.initial_target_visible = self.renderer.object_visible(
                    initial.state, self.physics.data.time, indices[0], initial.vision['front_rgb']['color'],
                    center_only=False)
        if self.initial_target_visible is True:
            self.close()
            raise ValueError(f'{inst.task_id} seed {seed}: final target is recognizable in the initial frame')
        return initial

    def _observation(self):
        state = self.physics.state()
        rgb = self.renderer.render(state, self.physics.data.time)
        return UnderwaterObservation(vision={'front_rgb': {'color': rgb}}, state=state,
            instruction=self.instance.language_instruction, goal_pos=None,
            extra_info={'task_id': self.instance.task_id, 'seed': self.instance.seed,
                        'scene_id': self.instance.scene_id, 'sim_time': float(self.physics.data.time)})

    def step(self, action):
        action = np.asarray(action, dtype=float).reshape(3)
        if not np.all(np.isfinite(action)): raise ValueError('Action must be finite')
        action = np.clip(action, -1, 1)
        wrench = np.array([80*action[0], 0, 60*action[1], 0, 0, 20*action[2]], dtype=np.float32)
        contacts = set()
        step_start = self.physics.state()[:3].copy()
        for _ in range(self.decimation):
            old = self.physics.state()[:3]
            contacts.update(self.physics.step(wrench))
            self.path_length += float(np.linalg.norm(self.physics.state()[:3]-old))
        contact = bool(contacts)
        self.collisions += int(contact)
        self.terrain_collisions += int("terrain" in contacts)
        self.object_collisions += int("task_object" in contacts)
        self.scene_rock_collisions += int('scene_rock' in contacts)
        self.scene_ship_collisions += int('scene_ship' in contacts)
        self.scene_prop_collisions += int('scene_prop' in contacts)
        self.count += 1
        obs = self._observation()
        if self.instance.task_id == 'T14':
            self.pipeline_steps += 1
            pipeline = np.asarray([self.instance.start_pos] + self.instance.waypoints) + [0, 0, -.8]
            self.pipeline_near_steps += int(distance_to_polyline(obs.state[:3], pipeline) <= 3.)
        visibility = None
        if self.stage_monitor.index < len(self.instance.stages):
            stage = self.instance.stages[self.stage_monitor.index]
            if (stage.kind == 'observe' and hasattr(self.renderer, 'object_visible')
                    and np.linalg.norm(obs.state[:3] - stage.position) <= stage.radius_m):
                indices = ([-2] if stage.object_name == 'native_ship' else
                           [i for i, obj in enumerate(self.instance.objects) if obj.name == stage.object_name])
                if len(indices) == 1:
                    visible = self.renderer.object_visible(obs.state, self.physics.data.time, indices[0],
                                                           obs.vision['front_rgb']['color'])
                    visibility = {stage.object_name: visible}
        self.stage_monitor.update(step_start, obs.state[:3], obs.state[7:10], visibility=visibility)
        # Pilot waypoint proximity is not the v2 directional/visual task scoring.
        checkpoints = self.instance.waypoints[:-1]
        if self.reached < len(checkpoints):
            if np.linalg.norm(obs.state[:3] - checkpoints[self.reached]) <= self.instance.goal_tolerance_m:
                self.reached += 1
        distance = float(np.linalg.norm(obs.state[:3]-self.instance.goal_pos))
        route_completed = distance <= self.instance.goal_tolerance_m and self.reached == len(checkpoints)
        bounds = self.physics.terrain_bounds
        outside = bool(np.any(obs.state[:3] < bounds[0]) or np.any(obs.state[:3] > bounds[1]))
        stage_met = (self.stage_monitor.complete and
                     (not self.pipeline_steps or self.pipeline_near_steps/self.pipeline_steps >= .9))
        coverage_available = self.physics.scene_instances_available and (
            self.instance.task_id not in {'T08', 'T15'} or self.physics.scene_ship_proxy)
        # This is a proxy-level episode signal. It does not certify the full
        # benchmark, which also requires uncovered assets and task semantics.
        proxy_success = bool(stage_met and self.initial_target_visible is False and not self.collisions
                             and not outside and coverage_available)
        done = self.stage_monitor.complete or outside or self.count >= self.instance.max_steps
        return StepResult(obs, 10. if proxy_success else -.05*distance - float(contact), done,
            {'success': proxy_success, 'success_scope': 'stage_conditions_and_available_collision_proxies',
             'route_completed': route_completed, 'goal_distance_m': distance,
             'collision_count': self.collisions,
             'spl': None,  # No validated ordered shortest path is available for these pilots.
             'task_progress': self.stage_monitor.index / max(1, len(self.instance.stages)),
             'checkpoints_reached': self.reached, 'checkpoints_required': len(checkpoints),
             'stages_reached': self.stage_monitor.index, 'stages_required': len(self.instance.stages),
             'stage_conditions_met': stage_met,
             'pipeline_follow_fraction': (self.pipeline_near_steps / self.pipeline_steps
                                          if self.pipeline_steps else None),
             'initial_target_visible': self.initial_target_visible,
             'benchmark_success': None,
             'applied_wrench': wrench, 'step': self.count,
             'terrain_collision_steps': self.terrain_collisions, 'object_collision_steps': self.object_collisions,
             'scene_rock_collision_steps': self.scene_rock_collisions,
             'scene_rock_proxy_count': self.physics.scene_rock_count,
             'scene_ship_collision_steps': self.scene_ship_collisions,
             'scene_ship_proxy': self.physics.scene_ship_proxy,
             'scene_prop_collision_steps': self.scene_prop_collisions,
             'scene_prop_proxy_count': self.physics.scene_prop_count,
             'scene_instances_available': self.physics.scene_instances_available,
             'scene_ship_mesh_available': self.physics.scene_ship_mesh_available,
             'outside_terrain_bounds': outside})

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
