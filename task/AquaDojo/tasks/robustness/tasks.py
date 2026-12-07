"""Dimension 5: Environmental Robustness (T17..T20)."""

from __future__ import annotations

import numpy as np

from task.AquaDojo.tasks.avoidance.tasks import NavigateCoralFieldTask
from task.AquaDojo.tasks.base_task import BaseUnderwaterTask, TaskInstance
from task.AquaDojo.tasks.basic.tasks import MoveForwardTask


class LowVisibilityNavigationTask(BaseUnderwaterTask):
    task_id = "T17"
    task_name = "low_visibility_navigation"
    dimension = "robustness"
    scene_id = "S02_coral_reef"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        base = NavigateCoralFieldTask().generate(seed)
        base.task_id = self.task_id
        base.task_name = self.task_name
        base.dimension = self.dimension
        base.turbidity = float(rng.uniform(0.65, 0.85))
        base.language_instruction = f"[Low Visibility] {base.language_instruction}"
        return base


class LowLightNavigationTask(BaseUnderwaterTask):
    task_id = "T18"
    task_name = "low_light_navigation"
    dimension = "robustness"
    scene_id = "S03_underwater_canyon"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        base = MoveForwardTask().generate(seed)
        base.task_id = self.task_id
        base.task_name = self.task_name
        base.dimension = self.dimension
        base.scene_id = self.scene_id
        base.light_intensity = float(rng.uniform(0.15, 0.35))
        base.language_instruction = f"[Low Light] {base.language_instruction}"
        return base


class CrossCurrentNavigationTask(BaseUnderwaterTask):
    task_id = "T19"
    task_name = "cross_current_navigation"
    dimension = "robustness"
    scene_id = "S01_open_seabed"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        base = MoveForwardTask().generate(seed)
        base.task_id = self.task_id
        base.task_name = self.task_name
        base.dimension = self.dimension
        side = float(rng.choice([-1.0, 1.0]))
        base.current_mps = [0.0, round(side * float(rng.uniform(0.25, 0.45)), 3), 0.0]
        base.language_instruction = f"[Cross Current] {base.language_instruction}"
        return base


class VariableCurrentNavigationTask(BaseUnderwaterTask):
    task_id = "T20"
    task_name = "variable_current_navigation"
    dimension = "robustness"
    scene_id = "S02_coral_reef"

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        base = NavigateCoralFieldTask().generate(seed)
        base.task_id = self.task_id
        base.task_name = self.task_name
        base.dimension = self.dimension
        base.current_mps = [0.0, round(float(rng.uniform(0.2, 0.35)), 3), 0.0]
        base.variable_current = True
        base.language_instruction = f"[Variable Current] {base.language_instruction}"
        return base
