"""Seeded candidate routes for the Abyssal Garden long-route pilots."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from env.planner_manager.planar_navigation import AbyssalDensityMap
from task.AquaDojo.tasks.base_task import SceneObject, TaskInstance, TaskStage

TERRAIN = Path(__file__).resolve().parents[3] / 'assets/scenes/abyssal_garden/full_terrain.density'


@lru_cache(maxsize=1)
def _native_static_proxies():
    path = TERRAIN.with_name('upstream_instances.json')
    if not path.exists():
        raise FileNotFoundError(f'Native scene instances are required for route planning: {path}')
    with path.open() as handle:
        source = json.load(handle)
    solids = np.asarray(source['solids'], dtype=float).reshape(-1, 12)
    rock_groups = [solids[start:start+count] for start, count in source['ranges'][:4] if count]
    rock_groups += [np.asarray(v, dtype=float).reshape(-1, 12) for v in source['chunks'][:6] if v]
    prop_groups = [np.asarray(v, dtype=float).reshape(-1, 12) for v in source['props'] if v]
    result = []
    for groups, scale in [(rock_groups, 1.15), (prop_groups, 1.4)]:
        rows = np.concatenate(groups)
        rows = rows[rows[:, 3] >= .5]
        pos = np.column_stack((rows[:, 0], -rows[:, 2], rows[:, 1]+45.))
        radius = rows[:, 3] * scale
        result.append(np.column_stack((pos, radius)))
    return np.concatenate(result)


def _native_segment_clear(a, b, margin=1.2):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    static = _native_static_proxies()
    radii = static[:, 3] + margin
    low, high = np.minimum(a, b), np.maximum(a, b)
    relevant = np.all(static[:, :3] + radii[:, None] >= low, axis=1) & np.all(
        static[:, :3] - radii[:, None] <= high, axis=1)
    static, radii = static[relevant], radii[relevant]
    direction = b-a
    length = float(np.dot(direction, direction))
    t = np.clip(((static[:, :3]-a) @ direction) / max(length, 1e-12), 0, 1)
    distance = np.linalg.norm(static[:, :3] - (a+t[:, None]*direction), axis=1)
    return bool(np.all(distance > radii))


def _canyon_route(rng):
    """Sample a turning route with a physical blocker on the direct shortcut."""
    density = AbyssalDensityMap(TERRAIN, 7.)
    columns = np.array([-12., -8., -4., 4., 8., 12.])
    for _ in range(512):
        x = rng.choice(columns, 5)
        y = np.array([40., 24., 8., -8., -25.]) + rng.uniform(-.5, .5, 5)
        path = np.column_stack((x, y, np.full(5, 7.)))
        if not all(density.segment_clear_3d(a, b) for a, b in zip(path, path[1:])):
            continue
        if not all(_native_segment_clear(a, b) for a, b in zip(path, path[1:])):
            continue
        segments = np.diff(path[:, :2], axis=0)
        headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
        if np.abs(np.diff(headings)).sum() < math.radians(75):
            continue
        blocker = (path[0] + path[-1]) / 2
        clearance = []
        for a, b in zip(path, path[1:]):
            v = b[:2] - a[:2]
            t = np.clip(np.dot(blocker[:2]-a[:2], v) / np.dot(v, v), 0, 1)
            clearance.append(np.linalg.norm(blocker[:2] - (a[:2] + t*v)))
        if min(clearance) < 2.4 or not density.segment_clear_3d(blocker, blocker):
            continue
        if rng.integers(2):
            path = path[::-1].copy()
        return path, blocker
    raise ValueError('No turning canyon route with a clear blocker was found for this seed')


def _validate_task_semantics(instance, path):
    """Reject layouts whose generated objects contradict their instructions."""
    objects = {obj.name: obj for obj in instance.objects}
    if instance.task_id in {'T05', 'T11'}:
        landmark = np.asarray(objects['landmark_rock'].pos[:2])
        if instance.task_id == 'T05':
            direction = np.asarray(path[2][:2]) - path[1][:2]
            offset = landmark - np.asarray(path[2][:2])
            if direction[0]*offset[1] - direction[1]*offset[0] <= 0:
                raise ValueError('T05 rock is not to the left of the instructed bypass')
        else:
            direction = np.asarray(path[-1][:2]) - path[-2][:2]
            target = np.asarray(objects['equipment'].pos[:2]) - landmark
            distractor = np.asarray(objects['distractor'].pos[:2]) - landmark
            target_side = direction[0]*target[1] - direction[1]*target[0]
            distractor_side = direction[0]*distractor[1] - direction[1]*distractor[0]
            if target_side >= 0 or distractor_side <= 0:
                raise ValueError('T11 objects do not match the instructed right/left relationship')
    if instance.task_id == 'T12':
        ship = np.array([59.5, -6.])
        approach = ship - np.asarray(path[0][:2])
        right = np.array([approach[1], -approach[0]])
        target = objects['equipment']
        if np.dot(np.asarray(target.pos[:2]) - ship, right) <= 0:
            raise ValueError('T12 target is not on the shipwreck right side')
        sections = [o for o in instance.objects if o.kind == 'pipe_section']
        if not sections or min(np.linalg.norm(np.asarray(o.pos[:2])-target.pos[:2]) for o in sections) > 1:
            raise ValueError('T12 target is not at a pipeline end')
        if objects['yellow_distractor'].color_rgb != target.color_rgb:
            raise ValueError('T12 requires a same-color distractor')


def make_pilot(task, seed=0):
    # World coordinates are (source x, -source z, source y + 45).
    canyon = [[-10, 40, 7], [-10, 25, 7], [-5, 10, 7], [5, -5, 7], [5, -25, 7]]
    sponge = [[-53, 50, 7], [-62, 28, 7], [-54, 10, 7], [-60, -10, 7]]
    wreck = [[38, -46, 10], [50, -35, 10], [55, -20, 10], [58, 12, 10]]
    kelp = [[12, 62, 7], [-4, 70, 7], [-16, 84, 7], [-29, 90, 7],
            [-41, 70, 7], [-53, 50, 7], [-58, 28, 7], [-57, 10, 7]]
    plans = {
        'T01': (canyon, 'Follow the canyon and reach the equipment station.', [0, 0, 0]),
        'T02': ([[-10, 40, 7], [-10, 15, 7], [-5, 0, 7], [5, -10, 7], [10, -25, 7]],
                'Follow the canyon and turn around the rock to find the equipment.', [0, 0, 0]),
        'T03': ([[38, -46, 6], [50, -35, 8], [55, -20, 10], [58, 12, 13]],
                'Climb along the wreck-side slope to the observation equipment.', [0, 0, 0]),
        'T04': ([[38, -46, 15], [50, -35, 13], [55, -20, 11], [58, 12, 10]],
                'Descend along the slope to the equipment near the wreck.', [0, 0, 0]),
        'T05': (canyon, 'Pass to the right of the canyon rock and reach the exit.', [0, 0, 0]),
        'T06': (kelp[:6], 'Cross the kelp basin and reach the other side.', [0, 0, 0]),
        'T07': (sponge, 'Navigate through the sponge canyon.', [0, 0, 0]),
        'T08': ([[38, -46, 10], [38, -46, 38], [58, -8, 38], [70, 5, 38], [70, 5, 10]],
                'Climb over the wreck area and descend to the equipment.', [0, 0, 0]),
        'T09': (wreck, 'Find the yellow equipment among the colored boxes.', [0, 0, 0]),
        'T10': (wreck, 'Find the equipment box near the wreck, not the pipe.', [0, 0, 0]),
        'T11': (canyon, 'Find the equipment to the right of the rock when facing down the canyon.', [0, 0, 0]),
        'T12': ([[38, -46, 10], [50, -35, 10], [55, -20, 10], [70, 5, 10]],
                'Find the yellow box at the pipeline end, to the right of the shipwreck.', [0, 0, 0]),
        'T13': ([canyon[0], [-10, 55, 7]] + kelp[:6],
                'Visit the red kelp basin station, then the yellow canyon station.', [0, 0, 0]),
        'T14': (wreck[::-1] + [[22, -40, 10], [3, -53, 10], [3, -62, 10]],
                'Follow the pipeline to its terminal.', [0, 0, 0]),
        'T15': ([[3, -62, 10], [3, -53, 10], [22, -40, 10], [38, -46, 10],
                 [50, -35, 10], [48, -28, 15], [50, -22, 22], [48, -28, 15],
                 [50, -35, 10], [38, -46, 10], [22, -40, 10], [3, -53, 10], [3, -62, 10]],
                'Inspect the shipwreck and return to the launch point.', [0, 0, 0]),
        'T16': (kelp[2:] + [[-60, -10, 7], [-52, -36, 7], [-43, -43, 7], [-22, -43, 7],
                            [-10, -20, 7], [-6, -44, 7], [3, -53, 7], [3, -62, 7]],
                'Travel from the kelp basin through the canyon to the grotto entrance.', [0, 0, 0]),
        'T17': (canyon, 'Follow the canyon in turbid water to the equipment.', [0, 0, 0]),
        'T18': (wreck, 'Find the equipment near the wreck in low light.', [0, 0, 0]),
        'T19': (sponge, 'Navigate through the canyon in cross current.', [0, .3, 0]),
        'T20': ([[12, 62, 7], [-10, 55, 7], [-10, 40, 7], [-10, 20, 7], [-10, 0, 7], [-10, -20, 7],
                 [-6, -44, 7], [3, -53, 7], [3, -62, 7]],
                'Visit the red canyon station, then reach the grotto in changing current.', [0, .24, 0]),
    }
    path, instruction, current = plans[task]
    path = np.asarray(path, dtype=float)
    rng = np.random.default_rng(seed)
    blocker = None
    if task in {'T01', 'T17'}:
        path, blocker = _canyon_route(rng)
        instruction = ('Navigate around the rock through the canyon to the equipment station.' if task == 'T01'
                       else 'In turbid water, navigate around the rock to the equipment station.')
    if seed and task not in {'T01', 'T17'}:
        # Retry deterministic candidate offsets until the whole reference route
        # clears both the density grid and nearby native static proxies.
        base = path.copy()
        reverse = task == 'T07' and bool(rng.integers(2))
        native_margin = 2.0 if task == 'T12' else 1.2
        density = AbyssalDensityMap(TERRAIN, path[0, 2])
        for _ in range(60):
            offset = np.array([rng.uniform(-1., 1.), rng.uniform(-1., 1.), 0.])
            candidate = base + offset
            if reverse:
                candidate = candidate[::-1].copy()
            fraction = rng.uniform(0., .15)
            candidate[0] = candidate[0] * (1 - fraction) + candidate[1] * fraction
            if all(density.segment_clear_3d(a, b) and _native_segment_clear(a, b, native_margin)
                   for a, b in zip(candidate, candidate[1:])):
                path = candidate
                break
        else:
            raise ValueError(f'Could not sample a collision-clear {task} layout for seed {seed}')
        # Locally perturb intermediate navigation points; retain only candidates
        # whose adjacent segments pass the same coarse terrain clearance test.
        last_outbound = len(path)//2 if task == 'T15' else len(path) - 1
        for i in range(1, last_outbound):
            if task == 'T08':
                continue  # Preserve the vertical clearances around the ship hull.
            for _ in range(12):
                candidate = path[i].copy()
                candidate[:2] += rng.uniform(-4., 4., 2)
                if (density.segment_clear_3d(path[i-1], candidate)
                        and density.segment_clear_3d(candidate, path[i+1])
                        and _native_segment_clear(path[i-1], candidate, native_margin)
                        and _native_segment_clear(candidate, path[i+1], native_margin)):
                    path[i] = candidate
                    break
        if task == 'T15':
            path[last_outbound+1:] = path[last_outbound-1::-1]
    target_swapped = task == 'T09' and seed != 0 and bool(rng.integers(2))
    if target_swapped:
        shifted_goal = path[-1].copy()
        shifted_goal[1] -= 4.
        if (AbyssalDensityMap(TERRAIN, shifted_goal[2]).segment_clear_3d(path[-2], shifted_goal)
                and _native_segment_clear(path[-2], shifted_goal)):
            path[-1] = shifted_goal
        else:
            target_swapped = False
    path = path.tolist()
    inspection_index = len(path)//2 if task == 'T15' else None
    inspection = path[inspection_index] if inspection_index is not None else path[-1]
    if task == 'T11':
        approach = np.asarray(path[-1][:2]) - np.asarray(path[-2][:2])
        left = np.array([-approach[1], approach[0]]) / np.linalg.norm(approach)
    equipment = (np.asarray(inspection) + [3., 0., 0.]).tolist() if task == 'T08' else inspection
    objects = [] if task == 'T15' else [SceneObject('equipment', 'container', equipment, .55, [235, 180, 35], False)]
    if blocker is not None:
        objects.append(SceneObject('route_blocker', 'rock', blocker.tolist(), 1., [90, 95, 105], True))
    if task in {'T09', 'T10', 'T11', 'T12', 'T18'}:
        distractor_offset = [*(left * 6), 0] if task == 'T11' else [0, 4 if target_swapped else -4, 0]
        distractor = (np.asarray(inspection) + distractor_offset).tolist()
        distractor_kind = 'pipe' if task in {'T10', 'T18'} else 'container'
        distractor_color = [235, 180, 35] if task == 'T11' else [40, 130, 230]
        objects.append(SceneObject('distractor', distractor_kind, distractor, .55, distractor_color, False))
    if task == 'T12':
        other = (np.asarray(inspection) + [-4, 4, 0]).tolist()
        objects.append(SceneObject('yellow_distractor', 'container', other, .55, [235, 180, 35], False))
        start, end = np.asarray(path[-2]), np.asarray(path[-1])
        pipe_yaw = math.atan2(end[1]-start[1], end[0]-start[0])
        count = int(np.ceil(np.linalg.norm(end[:2]-start[:2]) / .55))
        for t in (np.arange(count) + .5) / count:
            position = (start*(1-t) + end*t + [0, 0, -.8]).tolist()
            objects.append(SceneObject(f'composite_pipe_{len(objects)}', 'pipe_section', position, .3,
                                       [110, 130, 140], True, yaw_rad=pipe_yaw))
    if task in {'T02', 'T05', 'T11'}:
        landmark_base = inspection if task == 'T11' else path[2]
        if task in {'T02', 'T05'}:
            approach = np.asarray(path[2][:2]) - np.asarray(path[1][:2])
            left = np.array([-approach[1], approach[0]]) / np.linalg.norm(approach)
        landmark = (np.asarray(landmark_base) + [*(left * 3), 0.]).tolist()
        objects.append(SceneObject('landmark_rock', 'rock', landmark, 1., [90, 95, 105], True))
    if task in {'T13', 'T20'}:
        station_index = 2 if task == 'T13' else 4
        objects.append(SceneObject('station_a', 'container', path[station_index], .55, [200, 80, 50], False))
    if task == 'T14':
        # Short spheres conservatively approximate the visible pipe for contact.
        # The underlying pipe remains a simplified asset, not the native wreck.
        for a, b in zip(path, path[1:]):
            a, b = np.asarray(a), np.asarray(b)
            pipe_yaw = math.atan2(b[1]-a[1], b[0]-a[0])
            count = max(1, int(np.ceil(np.linalg.norm(b[:2]-a[:2]) / .55)))
            for t in (np.arange(count) + .5) / count:
                pos = (a*(1-t) + b*t + [0, 0, -.8]).tolist()
                objects.append(SceneObject(f'pipeline_{len(objects)}', 'pipe_section', pos, .3,
                                           [110, 130, 140], True, yaw_rad=pipe_yaw))
        for name, index in [('pipeline_joint_a', 2), ('pipeline_joint_b', 4)]:
            # The second joint otherwise sits inside native seabed geometry.
            pos = (np.asarray(path[index]) + [0, 0, -.8 if index == 2 else -.25]).tolist()
            objects.append(SceneObject(name, 'pipe_joint', pos, .65, [175, 130, 70], False))
    if seed:
        # Obstacles lie alongside the validated path with an explicit safety
        # margin; they are collidable proxies, not full-scene randomization.
        points = np.asarray(path)
        for j in range(3):
            for _ in range(30):
                k = int(rng.integers(len(path)-1))
                a, b = points[k], points[k+1]
                direction = b[:2] - a[:2]
                norm = np.linalg.norm(direction)
                if norm < 1e-6:
                    continue
                normal = np.array([-direction[1], direction[0]]) / norm
                pos = a + rng.uniform(.2, .8) * (b-a)
                pos[:2] += normal * rng.choice([-1, 1]) * rng.uniform(1.6, 2.8)
                radius = float(rng.uniform(.4, .7))
                clear = True
                for c, d in zip(points, points[1:]):
                    v = d[:2] - c[:2]
                    t = np.clip(np.dot(pos[:2]-c[:2], v) / max(np.dot(v, v), 1e-12), 0, 1)
                    if np.linalg.norm(pos[:2] - (c[:2] + t*v)) < radius + .8:
                        clear = False
                        break
                if clear and AbyssalDensityMap(TERRAIN, pos[2]).segment_clear(pos, pos):
                    objects.append(SceneObject(f'clutter_{j}', 'rock', pos.tolist(), radius,
                                               [90, 95, 105], True))
                    break
    d = np.asarray(path[2] if task == 'T08' else path[1]) - path[0]
    yaw = math.atan2(d[1], d[0]) + (float(rng.uniform(-.2, .2)) if seed else 0.)
    if task in {'T19', 'T20'} and seed:
        current = [0, float(rng.uniform(.15, .35)) * rng.choice([-1, 1]), 0]
    instance = TaskInstance(task, 'long_route_pilot', 'prototype', 'abyssal_garden_full', seed,
        path[0], yaw, path[-1], path[1:], instruction, objects=objects,
        current_mps=current, variable_current=task == 'T20', max_steps=12000 if task == 'T16' else 9000,
        goal_tolerance_m=1.0,
        turbidity=float(rng.uniform(.65, .8)) if task == 'T17' else (float(rng.uniform(.22, .55)) if seed else .22),
        light_intensity=(float(rng.uniform(.2, .35)) if task == 'T18'
                         else (float(rng.uniform(.65, 1.0)) if seed else 1.)))
    instance.camera_offset = ([.32 + float(rng.uniform(-.02, .02)), float(rng.uniform(-.02, .02)),
                               .04 + float(rng.uniform(-.01, .01))] if seed else [.32, 0., .04])
    instance.camera_yaw = float(rng.uniform(-.04, .04)) if seed else 0.
    stages = []
    for i in range(1, len(path)-1):
        direction = np.asarray(path[i]) - np.asarray(path[i-1])
        if np.linalg.norm(direction) < 1e-6:
            continue
        if task == 'T15' and i == inspection_index:
            stages.append(TaskStage('observe', path[i], radius_m=2., object_name='native_ship', hold_steps=60))
        elif task == 'T08' and i in {1, len(path)-2}:
            stages.append(TaskStage('arrive', path[i], radius_m=1., hold_steps=40))
        else:
            stages.append(TaskStage('gate', path[i], radius_m=3., direction=direction.tolist()))
        if (task == 'T13' and i == 2) or (task == 'T20' and i == 4):
            stages.append(TaskStage('observe', path[i], radius_m=5., object_name='station_a', hold_steps=40))
        if task == 'T14' and i in {2, 4}:
            stages.append(TaskStage('observe', path[i], radius_m=5.,
                                    object_name='pipeline_joint_a' if i == 2 else 'pipeline_joint_b', hold_steps=40,
                                    viewpoint=(np.asarray(path[i]) + [0, -2.5, 0]).tolist()))
    if task in {'T02', 'T03', 'T04', 'T08', 'T09', 'T10', 'T11', 'T12', 'T13', 'T14', 'T18'}:
        stages.append(TaskStage('observe', path[-1], radius_m=5., object_name='equipment', hold_steps=40))
    stages.append(TaskStage('arrive', path[-1], radius_m=2., hold_steps=40))
    instance.stages = stages
    _validate_task_semantics(instance, path)
    return instance, path

