import numpy as np
import pytest

from env.planner_manager.planar_navigation import AbyssalDensityMap, PathFollower, plan_planar, segment_clear
from src.eval_client.adapters.base import UnderwaterObservation


def test_plan_avoids_inflated_obstacle_and_rejects_blocked_endpoints():
    start, goal = [0, 0, -1], [8, 0, -1]
    obstacles = [([4, 0, -1], 1.5)]
    path = plan_planar(start, goal, obstacles)
    assert len(path) > 1
    assert np.allclose(path[-1], goal)
    assert all(segment_clear(a, b, obstacles) for a, b in zip([start] + path, path, strict=False))
    with pytest.raises(ValueError):
        plan_planar([4, 0, -1], goal, obstacles)


def test_tracker_continues_forward_after_passing_waypoint():
    tracker = PathFollower([0, 0, 0], [[2, 0, 0], [4, 0, 0]], lookahead=1)
    state = np.array([2.2, 0.1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    obs = UnderwaterObservation(vision={}, state=state, instruction='', goal_pos=np.array([4, 0, 0]))
    action = tracker.predict(obs)
    assert action[0] > 0
    assert abs(action[2]) < 0.2


def test_tracker_advances_at_a_sharp_turn_without_crossing_end_plane():
    tracker = PathFollower([0, 0, 0], [[10, 0, 0], [2, 5, 0]], lookahead=1.3)
    state = np.array([9.2, .1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    tracker.predict(UnderwaterObservation(vision={}, state=state, instruction=''))
    assert tracker.progress >= tracker.cumulative[1]


def test_planner_respects_terrain_on_every_segment():
    def terrain_clear(a, b):
        return segment_clear(a, b, [([4, 0], 1.25)])

    start, goal = [0, 0, 0], [8, 0, 0]
    path = plan_planar(start, goal, [], terrain_clear=terrain_clear)
    assert len(path) > 1
    assert all(terrain_clear(a, b) for a, b in zip([start] + path, path, strict=False))
    with pytest.raises(ValueError):
        plan_planar([4, 0, 0], goal, [], terrain_clear=terrain_clear)


def test_sloped_segment_checks_intermediate_heights():
    terrain = object.__new__(AbyssalDensityMap)
    terrain.grid = np.zeros((512, 80, 512), dtype=np.uint8)
    terrain.radius = .45
    terrain.grid[256, 19, 256] = 1
    assert not terrain.segment_clear_3d([0, 0, 0], [0, 0, 6])
    assert terrain.segment_clear_3d([3, 0, 0], [3, 0, 6])
