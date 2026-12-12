"""Registry of the twenty experimental long-route candidates.

These candidate routes do not yet implement the v2 benchmark success rules.
"""
from __future__ import annotations


class PilotTask:
    def __init__(self, task_id: str, name: str, dimension: str):
        self.task_id = task_id
        self.task_name = name
        self.dimension = dimension

    def generate(self, seed: int):
        from task.AquaDojo.tasks.long_route_pilot import make_pilot

        instance, _ = make_pilot(self.task_id, seed)
        instance.task_name = self.task_name
        instance.dimension = self.dimension
        return instance


_PILOTS = {
    'canyon_pilot': ('T01', 'basic'),
    'turn_pilot': ('T02', 'basic'),
    'ascent_pilot': ('T03', 'basic'),
    'descent_pilot': ('T04', 'basic'),
    'pillar_pilot': ('T05', 'avoidance'),
    'kelp_pilot': ('T06', 'avoidance'),
    'sponge_canyon_pilot': ('T07', 'avoidance'),
    'over_wreck_pilot': ('T08', 'avoidance'),
    'color_search_pilot': ('T09', 'grounding'),
    'object_search_pilot': ('T10', 'grounding'),
    'spatial_search_pilot': ('T11', 'grounding'),
    'wreck_search_pilot': ('T12', 'grounding'),
    'two_station_pilot': ('T13', 'long_horizon'),
    'pipeline_pilot': ('T14', 'long_horizon'),
    'wreck_return_pilot': ('T15', 'long_horizon'),
    'regional_crossing_pilot': ('T16', 'long_horizon'),
    'turbid_canyon_pilot': ('T17', 'robustness'),
    'low_light_pilot': ('T18', 'robustness'),
    'cross_current_pilot': ('T19', 'robustness'),
    'current_route_pilot': ('T20', 'robustness'),
}


def list_tasks() -> list[str]:
    return list(_PILOTS)


def list_tasks_by_dimension() -> dict[str, list[str]]:
    dimensions = {name: [] for name in ('basic', 'avoidance', 'grounding', 'long_horizon', 'robustness')}
    for name, (_, dimension) in _PILOTS.items():
        dimensions[dimension].append(name)
    return dimensions


def get_task(task_name: str) -> PilotTask:
    if task_name not in _PILOTS:
        raise KeyError(f'Unknown long-route pilot {task_name!r}; available: {list_tasks()}')
    task_id, dimension = _PILOTS[task_name]
    return PilotTask(task_id, task_name, dimension)
