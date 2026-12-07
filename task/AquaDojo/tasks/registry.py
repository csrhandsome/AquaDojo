"""AquaDojo 20-Task Registry across 5 Capability Dimensions."""

from __future__ import annotations

from task.AquaDojo.tasks.avoidance.tasks import (
    AvoidSingleRockTask,
    GoOverObstacleTask,
    NavigateCoralFieldTask,
    PassNarrowGapTask,
)
from task.AquaDojo.tasks.base_task import BaseUnderwaterTask
from task.AquaDojo.tasks.basic.tasks import (
    AscendToTargetTask,
    DescendToTargetTask,
    MoveForwardTask,
    TurnAndApproachTask,
)
from task.AquaDojo.tasks.grounding.tasks import (
    CompositionalTargetTask,
    FindColorTargetTask,
    FindObjectTargetTask,
    SpatialTargetTask,
)
from task.AquaDojo.tasks.long_horizon.tasks import (
    FollowPipelineTask,
    InspectAndReturnTask,
    MultiStageNavigationTask,
    VisitTwoWaypointsTask,
)
from task.AquaDojo.tasks.robustness.tasks import (
    CrossCurrentNavigationTask,
    LowLightNavigationTask,
    LowVisibilityNavigationTask,
    VariableCurrentNavigationTask,
)

TASK_REGISTRY: dict[str, type[BaseUnderwaterTask]] = {
    "move_forward": MoveForwardTask,
    "turn_and_approach": TurnAndApproachTask,
    "ascend_to_target": AscendToTargetTask,
    "descend_to_target": DescendToTargetTask,
    "avoid_single_rock": AvoidSingleRockTask,
    "navigate_coral_field": NavigateCoralFieldTask,
    "pass_narrow_gap": PassNarrowGapTask,
    "go_over_obstacle": GoOverObstacleTask,
    "find_color_target": FindColorTargetTask,
    "find_object_target": FindObjectTargetTask,
    "spatial_target": SpatialTargetTask,
    "compositional_target": CompositionalTargetTask,
    "visit_two_waypoints": VisitTwoWaypointsTask,
    "follow_pipeline": FollowPipelineTask,
    "inspect_and_return": InspectAndReturnTask,
    "multi_stage_navigation": MultiStageNavigationTask,
    "low_visibility_navigation": LowVisibilityNavigationTask,
    "low_light_navigation": LowLightNavigationTask,
    "cross_current_navigation": CrossCurrentNavigationTask,
    "variable_current_navigation": VariableCurrentNavigationTask,
}


def list_tasks() -> list[str]:
    """Return all 20 registered AquaDojo task names in T01..T20 order."""
    return list(TASK_REGISTRY.keys())


def list_tasks_by_dimension() -> dict[str, list[str]]:
    """Group all 20 tasks by their 5 capability dimensions."""
    grouped: dict[str, list[str]] = {
        "basic": [],
        "avoidance": [],
        "grounding": [],
        "long_horizon": [],
        "robustness": [],
    }
    for name, cls in TASK_REGISTRY.items():
        grouped[cls.dimension].append(name)
    return grouped


def get_task(task_name: str) -> BaseUnderwaterTask:
    """Instantiate a task generator by name."""
    if task_name not in TASK_REGISTRY:
        raise KeyError(f"Unknown AquaDojo task {task_name!r}")
    return TASK_REGISTRY[task_name]()
