import numpy as np

from scripts.AquaDojo.collect_long_route_pilot import make_pilot
from task.AquaDojo.tasks.registry import get_task, list_tasks


def test_seed_changes_reproducible_canyon_layout():
    first, path = make_pilot('T01', 2)
    repeated, same_path = make_pilot('T01', 2)
    reference, _ = make_pilot('T01', 0)
    assert path == same_path
    assert first.seed == repeated.seed == 2
    assert not np.allclose(first.start_pos, reference.start_pos)
    assert not np.allclose(first.goal_pos, reference.goal_pos)
    assert first.start_yaw_rad == repeated.start_yaw_rad
    assert [vars(obj) for obj in first.objects] == [vars(obj) for obj in repeated.objects]
    assert len([obj for obj in first.objects if obj.collidable]) >= 1
    assert first.camera_offset == repeated.camera_offset
    assert first.turbidity != reference.turbidity


def test_return_pilot_uses_distinct_outbound_and_home():
    instance, path = make_pilot('T15', 0)
    assert np.allclose(path[0], path[-1])
    inspection = path[len(path)//2]
    assert np.linalg.norm(np.asarray(inspection) - path[0]) > 40
    assert any(stage.object_name == 'native_ship' and np.allclose(stage.position, inspection)
               for stage in instance.stages)


def test_twenty_candidate_tasks_have_long_routes_and_stages():
    tasks = list_tasks()
    assert len(tasks) == 20
    for name in tasks:
        instance = get_task(name).generate(0)
        points = np.asarray([instance.start_pos] + instance.waypoints)
        assert np.linalg.norm(np.diff(points, axis=0), axis=1).sum() > 30
        assert instance.stages[-1].kind == 'arrive'
        assert any(stage.kind == 'gate' for stage in instance.stages)


def test_color_target_swaps_sides_across_seeds():
    sides = set()
    for seed in range(1, 12):
        instance, _ = make_pilot('T09', seed)
        target, distractor = instance.objects[:2]
        assert target.color_rgb != distractor.color_rgb
        sides.add(np.sign(target.pos[1] - distractor.pos[1]))
    assert sides == {-1, 1}


def test_over_ship_route_climbs_above_native_hull_before_crossing():
    instance, path = make_pilot('T08', 0)
    assert path[0][2] < 15
    assert path[1][:2] == path[0][:2]
    assert path[1][2] > 35.3 and path[2][2] > 35.3
    assert path[-1][2] < 15
    assert instance.stages[0].kind == 'arrive'


def test_compositional_target_is_right_of_ship_and_at_pipe_end():
    instance, path = make_pilot('T12', 0)
    ship = np.array([59.5, -6.])
    approach = ship - np.asarray(path[0][:2])
    right = np.array([approach[1], -approach[0]])
    assert np.dot(np.asarray(instance.goal_pos[:2]) - ship, right) > 0
    target = next(obj for obj in instance.objects if obj.name == 'equipment')
    same_color = [o for o in instance.objects if o.name == 'yellow_distractor']
    pipe = [o for o in instance.objects if o.kind == 'pipe_section']
    assert same_color[0].color_rgb == target.color_rgb
    assert min(np.linalg.norm(np.asarray(o.pos[:2]) - target.pos[:2]) for o in pipe) < 1


def test_canyon_seeds_turn_and_block_direct_shortcut():
    from env.planner_manager.planar_navigation import AbyssalDensityMap, segment_clear
    from task.AquaDojo.tasks.long_route_pilot import TERRAIN

    terrain = AbyssalDensityMap(TERRAIN, 7.)
    layouts = set()
    for seed in range(10):
        instance, path = make_pilot('T01', seed)
        points = np.asarray(path)
        directions = np.diff(points[:, :2], axis=0)
        headings = np.unwrap(np.arctan2(directions[:, 1], directions[:, 0]))
        assert np.abs(np.diff(headings)).sum() >= np.deg2rad(75)
        assert all(terrain.segment_clear_3d(a, b) for a, b in zip(points, points[1:]))
        rock = next(obj for obj in instance.objects if obj.name == 'route_blocker')
        assert not segment_clear(points[0], points[-1], [(rock.pos, rock.radius)])
        assert all(segment_clear(a, b, [(rock.pos, rock.radius + .8)]) for a, b in zip(points, points[1:]))
        layouts.add(tuple(points[:, 0]))
    assert len(layouts) >= 7
