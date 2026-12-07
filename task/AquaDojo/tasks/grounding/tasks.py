"""Dimension 3: Visual Grounding (T09..T12)."""

from __future__ import annotations

import numpy as np

from task.AquaDojo.tasks.base_task import BaseUnderwaterTask, SceneObject, TaskInstance


class FindColorTargetTask(BaseUnderwaterTask):
    task_id = "T09"
    task_name = "find_color_target"
    dimension = "grounding"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -3.5]
        swap = bool(rng.integers(0, 2))
        pos_a = [6.5, 2.0, -3.5]
        pos_b = [6.5, -2.0, -3.5]
        blue_pos = pos_a if not swap else pos_b
        red_pos = pos_b if not swap else pos_a
        objects = [
            SceneObject("blue_beacon", "beacon", blue_pos, radius=0.35, color_rgb=[45, 145, 255], collidable=False),
            SceneObject("red_beacon", "beacon", red_pos, radius=0.35, color_rgb=[235, 65, 55], collidable=False),
        ]
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=start,
            start_yaw_rad=0.0,
            goal_pos=blue_pos,
            waypoints=[blue_pos],
            language_instruction="Go to the blue beacon, not the red beacon.",
            objects=objects,
        )


class FindObjectTargetTask(BaseUnderwaterTask):
    task_id = "T10"
    task_name = "find_object_target"
    dimension = "grounding"
    scene_id = "S04_shipwreck"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -4.0]
        side = float(rng.choice([-1.0, 1.0]))
        container_pos = [6.5, round(side * 2.2, 2), -4.5]
        pipe_pos = [6.5, round(-side * 2.2, 2), -4.5]
        objects = [
            SceneObject(
                "cargo_container", "container", container_pos, radius=0.6, color_rgb=[230, 120, 40], collidable=False
            ),
            SceneObject("pipe_stack", "pipe", pipe_pos, radius=0.6, color_rgb=[110, 130, 140], collidable=True),
        ]
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=start,
            start_yaw_rad=0.0,
            goal_pos=container_pos,
            waypoints=[container_pos],
            language_instruction="Navigate to the sunken cargo container on the seabed.",
            objects=objects,
        )


class SpatialTargetTask(BaseUnderwaterTask):
    task_id = "T11"
    task_name = "spatial_target"
    dimension = "grounding"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -3.5]
        rock_pos = [5.0, float(rng.uniform(-0.5, 0.5)), -3.5]
        left_beacon = [6.5, round(rock_pos[1] + 2.0, 2), -3.5]
        right_beacon = [6.5, round(rock_pos[1] - 2.0, 2), -3.5]
        choose_left = bool(rng.integers(0, 2))
        goal = left_beacon if choose_left else right_beacon
        side_word = "left" if choose_left else "right"
        objects = [
            SceneObject(
                "landmark_rock",
                "rock",
                [round(v, 2) for v in rock_pos],
                radius=0.7,
                color_rgb=[85, 90, 100],
                collidable=True,
            ),
            SceneObject("beacon_left", "beacon", left_beacon, radius=0.35, color_rgb=[255, 205, 50], collidable=False),
            SceneObject(
                "beacon_right", "beacon", right_beacon, radius=0.35, color_rgb=[255, 205, 50], collidable=False
            ),
        ]
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=start,
            start_yaw_rad=0.0,
            goal_pos=goal,
            waypoints=[goal],
            language_instruction=f"Go to the beacon on the {side_word} side of the rock.",
            objects=objects,
        )


class CompositionalTargetTask(BaseUnderwaterTask):
    task_id = "T12"
    task_name = "compositional_target"
    dimension = "grounding"
    scene_id = "S04_shipwreck"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -4.0]
        wreck_pos = [5.0, 0.0, -4.2]
        goal = [6.8, round(-2.2 + float(rng.uniform(-0.3, 0.3)), 2), -3.8]
        distractor = [6.8, round(2.2 + float(rng.uniform(-0.3, 0.3)), 2), -3.8]
        objects = [
            SceneObject("shipwreck", "shipwreck", wreck_pos, radius=1.0, color_rgb=[110, 65, 45], collidable=True),
            SceneObject("yellow_beacon_right", "beacon", goal, radius=0.35, color_rgb=[255, 215, 40], collidable=False),
            SceneObject(
                "blue_beacon_left", "beacon", distractor, radius=0.35, color_rgb=[45, 145, 255], collidable=False
            ),
        ]
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=start,
            start_yaw_rad=0.0,
            goal_pos=goal,
            waypoints=[goal],
            language_instruction="Navigate to the yellow beacon to the right of the shipwreck.",
            objects=objects,
        )
