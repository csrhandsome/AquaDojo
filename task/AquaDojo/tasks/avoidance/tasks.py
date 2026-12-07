"""Dimension 2: Obstacle Avoidance (T05..T08)."""

from __future__ import annotations

import numpy as np

from task.AquaDojo.tasks.base_task import BaseUnderwaterTask, SceneObject, TaskInstance


class AvoidSingleRockTask(BaseUnderwaterTask):
    task_id = "T05"
    task_name = "avoid_single_rock"
    dimension = "avoidance"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, float(rng.uniform(-0.5, 0.5)), -3.5]
        goal = [round(float(rng.uniform(6.5, 8.5)), 2), float(rng.uniform(-0.5, 0.5)), -3.5]
        rock_pos = [round(0.5 * (start[0] + goal[0]), 2), round(0.5 * (start[1] + goal[1]), 2), -3.5]
        side = float(rng.choice([-1.0, 1.0]))
        wp = [rock_pos[0], round(rock_pos[1] + side * 1.8, 2), -3.5]
        objects = [
            SceneObject("center_rock", "rock", rock_pos, radius=0.85, color_rgb=[90, 95, 105], collidable=True),
            SceneObject("goal_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 205, 50], collidable=False),
        ]
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=[round(v, 2) for v in start],
            start_yaw_rad=0.0,
            goal_pos=[round(v, 2) for v in goal],
            waypoints=[wp, [round(v, 2) for v in goal]],
            language_instruction="Navigate around the rock to reach the beacon.",
            objects=objects,
        )


class NavigateCoralFieldTask(BaseUnderwaterTask):
    task_id = "T06"
    task_name = "navigate_coral_field"
    dimension = "avoidance"
    scene_id = "S02_coral_reef"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -3.5]
        goal = [round(float(rng.uniform(8.2, 9.8)), 2), round(float(rng.uniform(-1.5, 1.5)), 2), -3.5]
        objects: list[SceneObject] = [
            SceneObject("goal_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 210, 50], collidable=False)
        ]
        for i in range(4):
            cx = round(2.0 + i * 1.35, 2)
            cy = round((1.1 if i % 2 == 0 else -1.1) + float(rng.uniform(-0.3, 0.3)), 2)
            objects.append(
                SceneObject(
                    f"coral_{i}", "coral", [cx, cy, -3.5], radius=0.65, color_rgb=[220, 105, 70], collidable=True
                )
            )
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
            language_instruction="Navigate through the coral reef without touching the corals.",
            objects=objects,
        )


class PassNarrowGapTask(BaseUnderwaterTask):
    task_id = "T07"
    task_name = "pass_narrow_gap"
    dimension = "avoidance"
    scene_id = "S03_underwater_canyon"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        gap_y = round(float(rng.uniform(-1.0, 1.0)), 2)
        gap_x = round(float(rng.uniform(3.5, 4.5)), 2)
        start = [0.0, 0.0, -3.5]
        goal = [8.0, gap_y, -3.5]
        objects = [
            SceneObject(
                "rock_left", "rock", [gap_x, gap_y + 1.65, -3.5], radius=0.85, color_rgb=[70, 80, 90], collidable=True
            ),
            SceneObject(
                "rock_right", "rock", [gap_x, gap_y - 1.65, -3.5], radius=0.85, color_rgb=[70, 80, 90], collidable=True
            ),
            SceneObject("goal_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 210, 50], collidable=False),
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
            waypoints=[[gap_x, gap_y, -3.5], goal],
            language_instruction="Pass through the narrow gap between the two rocks.",
            objects=objects,
        )


class GoOverObstacleTask(BaseUnderwaterTask):
    task_id = "T08"
    task_name = "go_over_obstacle"
    dimension = "avoidance"
    scene_id = "S04_shipwreck"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -4.2]
        goal = [round(float(rng.uniform(7.5, 9.0)), 2), float(rng.uniform(-0.6, 0.6)), -4.2]
        wreck_x = round(0.5 * goal[0], 2)
        objects = [
            SceneObject(
                "shipwreck_section",
                "shipwreck",
                [wreck_x, 0.0, -4.3],
                radius=1.15,
                color_rgb=[110, 65, 45],
                collidable=True,
            ),
            SceneObject("goal_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 200, 45], collidable=False),
        ]
        return TaskInstance(
            task_id=self.task_id,
            task_name=self.task_name,
            dimension=self.dimension,
            scene_id=self.scene_id,
            seed=seed,
            start_pos=start,
            start_yaw_rad=0.0,
            goal_pos=[round(v, 2) for v in goal],
            waypoints=[[wreck_x, 0.0, -2.2], [round(v, 2) for v in goal]],
            language_instruction="Ascend over the shipwreck obstacle and reach the target beacon.",
            objects=objects,
        )
