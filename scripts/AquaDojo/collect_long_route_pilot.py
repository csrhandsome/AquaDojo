"""Experimental long-route videos; not yet the v2 benchmark evaluator."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from env.backends.abyssal_renderer import AbyssalRenderer
from env.backends.mujoco_physics import MujocoPhysics
from env.planner_manager.planar_navigation import AbyssalDensityMap, PathFollower
from task.AquaDojo.tasks.long_route_pilot import make_pilot
from task.AquaDojo.tasks.stage_monitor import StageMonitor, distance_to_polyline

TERRAIN = ROOT / 'assets/scenes/abyssal_garden/full_terrain.density'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=[f'T{i:02d}' for i in range(1, 21)])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=180)
    parser.add_argument('--chrome', default='google-chrome')
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--physics-only', action='store_true')
    parser.add_argument('--verify-stages', action='store_true',
                        help='Pause at observation stages and require all stages before finishing')
    parser.add_argument('--assume-visible', action='store_true',
                        help='Physics-only debugging: assume observations are visible; never benchmark evidence')
    args = parser.parse_args()
    if args.seed < 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error('--seed must be nonnegative and --max-steps must be positive')
    if args.assume_visible and not (args.physics_only and args.verify_stages):
        parser.error('--assume-visible requires both --physics-only and --verify-stages')
    if args.physics_only and args.verify_stages and not args.assume_visible:
        parser.error('--verify-stages requires real rendering or the explicitly simulated --assume-visible')
    instance, path = make_pilot(args.task, args.seed)
    if args.max_steps is None:
        args.max_steps = instance.max_steps
    for a, b in zip(path, path[1:]):
        if not AbyssalDensityMap(TERRAIN, a[2]).segment_clear_3d(a, b):
            raise ValueError(f'Coarse terrain blocks candidate segment {a} -> {b}')
    if not args.physics_only and args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    physics = MujocoPhysics(instance, terrain_path=TERRAIN)
    inspection_point = len(path)//2 if args.task == 'T15' else None
    if args.task == 'T08':
        controller = None
        over_mode = 'climb'
    else:
        outbound = path[1:inspection_point+1] if args.task == 'T15' else path[1:]
        controller = PathFollower(path[0], outbound, lookahead=1.3)
    returning = False
    inspecting = False
    inspection_steps = 0
    altitude_hold = 0
    outside_bounds = False
    renderer = None
    video = None
    cached_frame = None
    collisions = {'terrain': 0, 'task_object': 0, 'scene_rock': 0, 'scene_ship': 0, 'scene_prop': 0}
    first_contacts = {}
    reached = 0
    length = 0.0
    hold = 0
    initial_target_visible = None
    waypoint_nearest = np.full(len(path)-1, np.inf)
    stage_monitor = StageMonitor(instance.stages)
    pipeline_near_steps = 0
    pipeline = np.asarray(path) + [0, 0, -.8] if args.task == 'T14' else None
    try:
        if not args.physics_only:
            renderer = AbyssalRenderer(instance, width=args.width, height=args.height, chrome=args.chrome)
            initial_state = physics.state()
            initial_frame = renderer.render(initial_state, physics.data.time)
            cached_frame = initial_frame
            if int(initial_frame.max()) - int(initial_frame.min()) < 2:
                raise RuntimeError('WebGPU returned a uniform frame; refusing to save an invalid video')
            target_index = -2 if args.task == 'T15' else 0
            initial_target_visible = renderer.object_visible(
                initial_state, physics.data.time, target_index, initial_frame, center_only=False)
            if initial_target_visible:
                raise ValueError(f'{args.task} seed {args.seed}: final target is recognizable in the initial frame')
            video = imageio.get_writer(str(args.output), fps=20, codec='libx264', macro_block_size=1)
        from src.eval_client.adapters.base import UnderwaterObservation
        for step in range(args.max_steps):
            state = physics.state()
            before = state[:3].copy()
            waypoint_nearest = np.minimum(waypoint_nearest, np.linalg.norm(np.asarray(path[1:])-state[:3], axis=1))
            if args.task == 'T08' and over_mode == 'climb':
                if abs(state[2] - path[1][2]) < .5 and abs(state[9]) < .2:
                    altitude_hold += 1
                else:
                    altitude_hold = 0
                if altitude_hold >= 40:
                    controller = PathFollower(state[:3], path[2:-1], lookahead=1.3)
                    over_mode, altitude_hold = 'cross', 0
            elif args.task == 'T08' and over_mode == 'cross':
                if np.linalg.norm(state[:3] - path[-2]) < .6 and np.linalg.norm(state[7:10]) < .2:
                    altitude_hold += 1
                else:
                    altitude_hold = 0
                if altitude_hold >= 40:
                    over_mode = 'descend'
            elif args.task == 'T08' and over_mode == 'descend' and args.verify_stages:
                if abs(state[2] - path[-1][2]) < .5 and abs(state[9]) < .2:
                    over_mode = 'observe'
            if (args.task == 'T15' and not returning and np.linalg.norm(state[:3] - path[inspection_point]) < .6
                    and np.linalg.norm(state[7:10]) < .2):
                inspecting = True
            if args.task == 'T15' and inspecting and not returning:
                inspection_steps += 1
                inspection_index = next(i for i, stage in enumerate(instance.stages)
                                        if stage.object_name == 'native_ship')
                observed = stage_monitor.index > inspection_index
                if observed or (args.physics_only and inspection_steps >= 60):
                    controller = PathFollower(state[:3], path[inspection_point+1:], lookahead=1.3)
                    returning = True
            if video is not None:
                if cached_frame is None:
                    cached_frame = renderer.render(state, physics.data.time)
                video.append_data(cached_frame)
                cached_frame = None
            obs = UnderwaterObservation(vision={}, state=state, instruction=instance.language_instruction,
                                         goal_pos=np.asarray(instance.goal_pos), extra_info={})
            if args.task == 'T15' and inspecting and not returning:
                w, x, y, z = state[3:7]
                yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                desired = math.atan2(-6-state[1], 59.5-state[0])
                error = (desired-yaw+math.pi) % (2*math.pi)-math.pi
                fwd = math.cos(yaw)*state[7] + math.sin(yaw)*state[8]
                action = np.array([-.4*fwd, -.3*state[9], np.clip(.55*error-.4*state[12], -1, 1)])
            elif args.task == 'T08' and over_mode in {'climb', 'descend'}:
                altitude = path[1][2] if over_mode == 'climb' else path[-1][2]
                action = np.array([0., np.clip(.3*(altitude-state[2])-.3*state[9], -1, 1), 0.])
            elif (args.verify_stages and stage_monitor.index < len(instance.stages)
                  and instance.stages[stage_monitor.index].kind == 'gate'
                  and np.linalg.norm(state[:3]-instance.stages[stage_monitor.index].position) < 3.):
                stage = instance.stages[stage_monitor.index]
                direction = np.asarray(stage.direction, dtype=float)
                target = np.asarray(stage.position) + direction / np.linalg.norm(direction)
                delta = target - state[:3]
                w, x, y, z = state[3:7]
                yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                desired = math.atan2(delta[1], delta[0])
                error = (desired-yaw+math.pi) % (2*math.pi)-math.pi
                fwd = math.cos(yaw)*state[7] + math.sin(yaw)*state[8]
                speed = min(.5, .4*np.linalg.norm(delta[:2])) * max(0., math.cos(error))**2
                action = np.clip([.4*(speed-fwd), .3*delta[2]-.3*state[9], .55*error-.4*state[12]], -1, 1)
            elif (args.verify_stages and stage_monitor.index < len(instance.stages)
                  and instance.stages[stage_monitor.index].kind == 'observe'
                  and instance.stages[stage_monitor.index].object_name != 'native_ship'):
                stage = instance.stages[stage_monitor.index]
                target = next((o for o in instance.objects if o.name == stage.object_name), None)
                if target is None:
                    raise RuntimeError(f'No visible task object for stage {stage.object_name}')
                delta = np.asarray(target.pos) - state[:3]
                if target.kind == 'pipe_joint':
                    # The joint lies below the flight corridor. Descending to its
                    # centre intersects the collidable pipe before observation.
                    delta[2] = stage.position[2] - state[2]
                seeking_viewpoint = False
                if stage.viewpoint is not None:
                    view_delta = np.asarray(stage.viewpoint) - state[:3]
                    if np.linalg.norm(view_delta[:2]) > .55:
                        delta = view_delta
                        seeking_viewpoint = True
                w, x, y, z = state[3:7]
                yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
                desired = math.atan2(delta[1], delta[0])
                error = (desired-yaw+math.pi) % (2*math.pi)-math.pi
                fwd = math.cos(yaw)*state[7] + math.sin(yaw)*state[8]
                distance_xy = np.linalg.norm(delta[:2])
                stop_distance = .2 if seeking_viewpoint else (10. if stage.viewpoint is not None else 2.5)
                speed = min(.5, .5*max(0., distance_xy-stop_distance)) * max(0., math.cos(error))**2
                action = np.clip([.4*(speed-fwd), .3*delta[2]-.3*state[9], .55*error-.4*state[12]], -1, 1)
            elif args.task == 'T08' and over_mode == 'observe':
                action = np.array([0., np.clip(.3*(path[-1][2]-state[2])-.3*state[9], -1, 1), 0.])
            else:
                action = controller.predict(obs)
            wrench = np.array([80*action[0], 0, 60*action[1], 0, 0, 20*action[2]])
            contacts = set()
            for _ in range(5):
                old = physics.state()[:3]
                contacts.update(physics.step(wrench))
                length += float(np.linalg.norm(physics.state()[:3] - old))
            for name in contacts:
                collisions[name] += 1
                if name not in first_contacts:
                    first_contacts[name] = physics.state()[:3].tolist()
            state = physics.state()
            if pipeline is not None:
                pipeline_near_steps += int(distance_to_polyline(state[:3], pipeline) <= 3.)
            visible = None
            if args.assume_visible and stage_monitor.index < len(instance.stages):
                stage = instance.stages[stage_monitor.index]
                if stage.kind == 'observe':
                    visible = {stage.object_name: True}
            if renderer is not None and stage_monitor.index < len(instance.stages):
                stage = instance.stages[stage_monitor.index]
                if stage.kind == 'observe' and np.linalg.norm(state[:3]-stage.position) <= stage.radius_m:
                    indices = ([-2] if stage.object_name == 'native_ship' else
                               [j for j, obj in enumerate(instance.objects) if obj.name == stage.object_name])
                    if len(indices) == 1:
                        cached_frame = renderer.render(state, physics.data.time)
                        detected = renderer.object_visible(state, physics.data.time, indices[0], cached_frame)
                        visible = {stage.object_name: detected}
            stage_monitor.update(before, state[:3], state[7:10], visibility=visible)
            bounds = physics.terrain_bounds
            outside_bounds = bool(np.any(state[:3] < bounds[0]) or np.any(state[:3] > bounds[1]))
            if reached < len(path)-1 and np.linalg.norm(state[:3] - path[reached+1]) < 1.4:
                reached += 1
            distance = float(np.linalg.norm(state[:3] - path[-1]))
            if reached == len(path)-1 and distance < 1.0 and np.linalg.norm(state[7:10]) < .2:
                hold += 1
            else:
                hold = 0
            if outside_bounds or (stage_monitor.complete if args.verify_stages else hold >= 40):
                break
        result = {'task': args.task, 'seed': args.seed, 'start_pos': path[0], 'goal_pos': path[-1],
                  'waypoints': path[1:], 'stages': [vars(stage) for stage in instance.stages],
                  'initial_yaw_rad': instance.start_yaw_rad, 'instruction': instance.language_instruction,
                  'randomization': {'scene': instance.scene_id, 'turbidity': instance.turbidity,
                                    'light_intensity': instance.light_intensity,
                                    'current_mps': instance.current_mps, 'variable_current': instance.variable_current,
                                    'camera_offset': instance.camera_offset, 'camera_yaw': instance.camera_yaw,
                                    'objects': [vars(o) for o in instance.objects]},
                  'frames': step+1, 'duration_s': (step+1)/20,
                  'path_length_m': round(length, 2), 'final_distance_m': round(distance, 2),
                  'waypoints_reached': reached, 'waypoints_required': len(path)-1,
                  'waypoint_nearest_m': waypoint_nearest.round(3).tolist(),
                  'terminal_hold_s': hold/20, 'terrain_contact_steps': collisions['terrain'],
                  'task_object_contact_steps': collisions['task_object'],
                  'scene_rock_contact_steps': collisions['scene_rock'],
                  'scene_rock_proxy_count': physics.scene_rock_count,
                  'scene_ship_contact_steps': collisions['scene_ship'],
                  'scene_ship_proxy': physics.scene_ship_proxy,
                  'scene_prop_contact_steps': collisions['scene_prop'],
                  'scene_prop_proxy_count': physics.scene_prop_count,
                  'first_contacts': first_contacts,
                  'scene_instances_available': physics.scene_instances_available,
                  'scene_ship_mesh_available': physics.scene_ship_mesh_available,
                  'initial_target_visible': initial_target_visible,
                  'webgpu_adapter': renderer.adapter_info if renderer is not None else None,
                  'visibility_assumed': args.assume_visible,
                  'stages_reached': stage_monitor.index, 'stages_required': len(instance.stages),
                  'stage_conditions_met': (stage_monitor.complete and
                                           (pipeline is None or pipeline_near_steps/(step+1) >= .9)),
                  'pipeline_follow_fraction': pipeline_near_steps/(step+1) if pipeline is not None else None,
                  'outside_terrain_bounds': outside_bounds,
                  'route_completed': bool((stage_monitor.complete if args.verify_stages else hold >= 40)
                                          and (pipeline is None or not args.verify_stages
                                               or pipeline_near_steps/(step+1) >= .9)
                                          and not any(collisions.values()) and not outside_bounds),
                  'benchmark_success': None,
                  'limitations': ['candidate-stage checks do not yet implement every task-specific condition',
                                  'static rocks/corals use spheres and ship a convex hull; other assets lack collision',
                                  'initial target detection uses an approximate image difference'],
                  'output': None if args.physics_only else str(args.output)}
        if video is not None:
            video.close()
            video = None
        if not args.physics_only:
            args.output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
    finally:
        if video is not None:
            video.close()
        if renderer is not None:
            renderer.close()


if __name__ == '__main__':
    main()
