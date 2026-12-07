"""Dimension 1: Basic Navigation (T01..T04)."""

from __future__ import annotations

import math

import numpy as np

from task.AquaDojo.tasks.base_task import BaseUnderwaterTask, SceneObject, TaskInstance


class MoveForwardTask(BaseUnderwaterTask):
    task_id = "T01"
    task_name = "move_forward"
    dimension = "basic"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        yaw = float(rng.uniform(-0.35, 0.35))
        dist = float(rng.uniform(4.5, 7.5))
        start = [float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-3.5, -2.5))]
        goal = [
            round(start[0] + dist * math.cos(yaw), 2),
            round(start[1] + dist * math.sin(yaw), 2),
            round(start[2] + float(rng.uniform(-0.2, 0.2)), 2),
        ]
        beacon = SceneObject("yellow_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 215, 40], collidable=False)
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=[round(v, 2) for v in start],
            start_yaw_rad=round(yaw, 3),
            goal_pos=goal,
            waypoints=[goal],
            language_instruction="Navigate forward to the yellow beacon.",
            objects=[beacon],
        )


class TurnAndApproachTask(BaseUnderwaterTask):
    task_id = "T02"
    task_name = "turn_and_approach"
    dimension = "basic"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start_yaw = float(rng.uniform(-0.3, 0.3))
        turn_angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.25))
        target_angle = start_yaw + turn_angle
        dist = float(rng.uniform(4.5, 7.0))
        start = [0.0, float(rng.uniform(-0.8, 0.8)), -3.0]
        goal = [
            round(start[0] + dist * math.cos(target_angle), 2),
            round(start[1] + dist * math.sin(target_angle), 2),
            -3.0,
        ]
        beacon = SceneObject("red_beacon", "beacon", goal, radius=0.35, color_rgb=[235, 65, 55], collidable=False)
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=[round(v, 2) for v in start],
            start_yaw_rad=round(start_yaw, 3),
            goal_pos=goal,
            waypoints=[goal],
            language_instruction="Turn toward and approach the red beacon.",
            objects=[beacon],
        )


class AscendToTargetTask(BaseUnderwaterTask):
    task_id = "T03"
    task_name = "ascend_to_target"
    dimension = "basic"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-5.2, -4.5))]
        goal = [
            round(start[0] + float(rng.uniform(3.5, 5.5)), 2),
            round(start[1] + float(rng.uniform(-1.0, 1.0)), 2),
            round(start[2] + float(rng.uniform(2.0, 3.0)), 2),
        ]
        beacon = SceneObject("upper_beacon", "beacon", goal, radius=0.35, color_rgb=[80, 220, 255], collidable=False)
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=[round(v, 2) for v in start],
            start_yaw_rad=0.0,
            goal_pos=goal,
            waypoints=[goal],
            language_instruction="Ascend to the upper target beacon.",
            objects=[beacon],
        )


class DescendToTargetTask(BaseUnderwaterTask):
    task_id = "T04"
    task_name = "descend_to_target"
    dimension = "basic"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-2.0, -1.4))]
        goal = [
            round(start[0] + float(rng.uniform(3.5, 5.5)), 2),
            round(start[1] + float(rng.uniform(-1.0, 1.0)), 2),
            round(start[2] - float(rng.uniform(2.0, 3.0)), 2),
        ]
        beacon = SceneObject("seabed_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 200, 60], collidable=False)
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=[round(v, 2) for v in start],
            start_yaw_rad=0.0,
            goal_pos=goal,
            waypoints=[goal],
            language_instruction="Descend to the target beacon near the seabed.",
            objects=[beacon],
        )
