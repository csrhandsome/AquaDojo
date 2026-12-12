"""Base seed-controlled task generator for AquaDojo."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class SceneObject:
    """Visual/physical object in the underwater scene (beacon, rock, coral, container, shipwreck)."""

    name: str
    kind: str
    pos: list[float]
    radius: float = 0.5
    color_rgb: list[int] = field(default_factory=lambda: [255, 195, 45])
    collidable: bool = True
    yaw_rad: float = 0.0


@dataclass
class TaskStage:
    """Ordered stage. Observation stages require renderer visibility evidence."""

    kind: str
    position: list[float]
    radius_m: float = 2.0
    direction: list[float] | None = None
    object_name: str | None = None
    hold_steps: int = 1
    viewpoint: list[float] | None = None


@dataclass
class TaskInstance:
    """Concrete, seed-generated episode layout for a task."""

    task_id: str
    task_name: str
    dimension: str
    scene_id: str
    seed: int
    start_pos: list[float]
    start_yaw_rad: float
    goal_pos: list[float]
    waypoints: list[list[float]]
    language_instruction: str
    objects: list[SceneObject] = field(default_factory=list)
    turbidity: float = 0.22
    light_intensity: float = 1.0
    current_mps: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    variable_current: bool = False
    max_steps: int = 400
    goal_tolerance_m: float = 0.75
    stages: list[TaskStage] = field(default_factory=list)

    def to_env_config(self) -> dict[str, Any]:
        """Serialize layout into environment config dictionary."""
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "dimension": self.dimension,
            "scene_id": self.scene_id,
            "seed": self.seed,
            "start_pos": self.start_pos,
            "start_yaw_rad": self.start_yaw_rad,
            "goal_pos": self.goal_pos,
            "waypoints": self.waypoints,
            "language_instruction": self.language_instruction,
            "turbidity": self.turbidity,
            "light_intensity": self.light_intensity,
            "current_mps": self.current_mps,
            "variable_current": self.variable_current,
            "max_steps": self.max_steps,
            "goal_tolerance_m": self.goal_tolerance_m,
            "stages": [asdict(stage) for stage in self.stages],
            "obstacles": [{"name": o.name, "pos": o.pos, "radius": o.radius} for o in self.objects if o.collidable],
        }


class BaseUnderwaterTask:
    """Abstract seed-controlled task generator."""

    task_id: str = ""
    task_name: str = ""
    dimension: str = ""
    scene_id: str = "S01_open_seabed"

    def generate(self, seed: int) -> TaskInstance:
        """Generate a validated, seed-controlled TaskInstance."""
        rng = np.random.default_rng(seed)
        inst = self._sample_layout(rng, seed)
        self._validate_layout(inst)
        return inst

    def _sample_layout(self, rng: np.random.Generator, seed: int) -> TaskInstance:
        raise NotImplementedError

    @staticmethod
    def _validate_layout(inst: TaskInstance) -> None:
        """Ensure start and goal are collision-free with respect to collidable obstacles."""
        start = np.asarray(inst.start_pos, dtype=np.float32)
        goal = np.asarray(inst.goal_pos, dtype=np.float32)
        for obj in inst.objects:
            if not obj.collidable:
                continue
            c = np.asarray(obj.pos, dtype=np.float32)
            if float(np.linalg.norm(start - c)) <= obj.radius + 0.35:
                raise ValueError(
                    f"Invalid layout for {inst.task_name} seed={inst.seed}: start collides with {obj.name}"
                )
            if float(np.linalg.norm(goal - c)) <= obj.radius + 0.35:
                raise ValueError(f"Invalid layout for {inst.task_name} seed={inst.seed}: goal collides with {obj.name}")
        if math.isfinite(float(np.linalg.norm(goal - start))) is False:
            raise ValueError("Non-finite start/goal coordinates")
