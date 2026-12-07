"""Dimension 4: Long-Horizon Navigation (T13..T16)."""

from __future__ import annotations

import numpy as np

from task.AquaDojo.tasks.base_task import BaseUnderwaterTask, SceneObject, TaskInstance


class VisitTwoWaypointsTask(BaseUnderwaterTask):
    task_id = "T13"
    task_name = "visit_two_waypoints"
    dimension = "long_horizon"
    scene_id = "S02_coral_reef"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -3.5]
        wp1 = [round(float(rng.uniform(3.5, 4.5)), 2), round(float(rng.uniform(1.2, 2.2)), 2), -3.5]
        goal = [round(float(rng.uniform(7.5, 9.0)), 2), round(float(rng.uniform(-1.8, -0.8)), 2), -3.5]
        objects = [
            SceneObject("red_beacon", "beacon", wp1, radius=0.35, color_rgb=[235, 65, 55], collidable=False),
            SceneObject("blue_beacon", "beacon", goal, radius=0.35, color_rgb=[45, 145, 255], collidable=False),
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
            waypoints=[wp1, goal],
            language_instruction="First visit the red beacon, then proceed to the blue beacon.",
            objects=objects,
            max_steps=500,
        )


class FollowPipelineTask(BaseUnderwaterTask):
    task_id = "T14"
    task_name = "follow_pipeline"
    dimension = "long_horizon"
    scene_id = "S04_shipwreck"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -4.0]
        bend_y = round(float(rng.uniform(-1.5, 1.5)), 2)
        wp1 = [3.5, bend_y, -4.2]
        wp2 = [7.0, bend_y, -4.2]
        goal = [10.0, round(bend_y + float(rng.uniform(-1.0, 1.0)), 2), -4.2]
        objects = [
            SceneObject("pipe_end_beacon", "beacon", goal, radius=0.35, color_rgb=[255, 200, 45], collidable=False),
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
            waypoints=[wp1, wp2, goal],
            language_instruction="Follow the underwater pipeline until the terminal beacon.",
            objects=objects,
            max_steps=500,
        )


class InspectAndReturnTask(BaseUnderwaterTask):
    task_id = "T15"
    task_name = "inspect_and_return"
    dimension = "long_horizon"
    scene_id = "S04_shipwreck"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -3.8]
        inspect_pt = [round(float(rng.uniform(4.5, 6.0)), 2), round(float(rng.uniform(-1.0, 1.0)), 2), -3.8]
        return_pt = [0.2, 0.0, -3.8]
        objects = [
            SceneObject(
                "wreck_inspect_marker", "beacon", inspect_pt, radius=0.35, color_rgb=[255, 180, 40], collidable=False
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
            goal_pos=return_pt,
            waypoints=[inspect_pt, return_pt],
            language_instruction="Inspect the shipwreck marker and return to the launch zone.",
            objects=objects,
            max_steps=600,
        )


class MultiStageNavigationTask(BaseUnderwaterTask):
    task_id = "T16"
    task_name = "multi_stage_navigation"
    dimension = "long_horizon"
    scene_id = "S03_underwater_canyon"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        start = [0.0, 0.0, -2.5]
        canyon_mid = [4.0, round(float(rng.uniform(-0.8, 0.8)), 2), -2.5]
        dive_pt = [7.5, canyon_mid[1], -4.8]
        goal = [9.5, round(canyon_mid[1] + float(rng.uniform(-0.8, 0.8)), 2), -4.8]
        objects = [
            SceneObject(
                "canyon_wall_l",
                "rock",
                [4.0, canyon_mid[1] + 2.0, -3.5],
                radius=0.8,
                color_rgb=[70, 80, 90],
                collidable=True,
            ),
            SceneObject(
                "canyon_wall_r",
                "rock",
                [4.0, canyon_mid[1] - 2.0, -3.5],
                radius=0.8,
                color_rgb=[70, 80, 90],
                collidable=True,
            ),
            SceneObject("container_goal", "container", goal, radius=0.5, color_rgb=[230, 120, 40], collidable=False),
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
            waypoints=[canyon_mid, dive_pt, goal],
            language_instruction="Traverse the canyon, descend, and navigate to the cargo container.",
            objects=objects,
            max_steps=600,
        )
