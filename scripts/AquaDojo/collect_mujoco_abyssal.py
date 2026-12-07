"""Collect a T05 expert trajectory using MuJoCo and the original WebGPU scene."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env.backends.mujoco_env import MujocoAbyssalEnv
from env.planner_manager.planar_navigation import AbyssalDensityMap, PathFollower, plan_planar
from src.data_collection.hdf5_writer import AquaDojoHDF5Writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=360)
    parser.add_argument('--chrome', default='google-chrome')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1: parser.error('--steps must be positive')
    if args.output.exists(): raise FileExistsError(args.output)
    env = MujocoAbyssalEnv(args.width, args.height, args.chrome)
    try:
        obs = env.reset(seed=args.seed)
        inst = env.instance
        obstacle = next(o for o in inst.objects if o.collidable)
        density = AbyssalDensityMap(ROOT / 'assets/scenes/abyssal_garden/full_terrain.density', inst.start_pos[2])
        path = plan_planar(inst.start_pos, inst.goal_pos, [(obstacle.pos, obstacle.radius + 1.0)],
                           terrain_clear=density.segment_clear)
        controller = PathFollower(inst.start_pos, path, lookahead=.9)
        writer = AquaDojoHDF5Writer()
        writer.start_episode({'task_id': inst.task_id, 'task_name': inst.task_name, 'scene_id': inst.scene_id,
            'seed': inst.seed, 'backend': env.backend, 'language_instruction': inst.language_instruction,
            'start_pose': inst.start_pos, 'goal_pose': inst.goal_pos,
            'environment_config': {'physics_hz': 100, 'control_hz': 20, 'resolution': [args.width, args.height],
             'objects': [vars(o) for o in inst.objects], 'planned_waypoints': path,
             'collision_scope': 'task sphere and local 0.75 m terrain density voxel approximation',
             'terrain_bounds_m': env.physics.terrain_bounds.tolist(),
             'camera': 'original Abyssal Garden WebGPU, full body orientation', 'seed_scope': 'task layout only'}})
        for step in range(args.steps):
            action = controller.predict(obs)
            result = env.step(action)
            done = result.done or step == args.steps-1
            writer.record_step(obs, action, result.info['applied_wrench'], step * env.control_dt, result.reward, done)
            obs = result.obs
            if done: break
        writer.update_metadata({"terminal_metrics": {k: v for k, v in result.info.items() if k != "applied_wrench"}})
        writer.save(args.output, success=result.info['success'])
        print(json.dumps({'output': str(args.output), 'frames': step+1, **{
            k: v for k, v in result.info.items() if k != 'applied_wrench'}}))
    finally:
        env.close()


if __name__ == '__main__':
    main()
