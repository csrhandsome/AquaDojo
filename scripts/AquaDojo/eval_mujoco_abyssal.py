"""Evaluate an XPolicy adapter in the experimental MuJoCo / WebGPU T05 environment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env.backends.mujoco_env import MujocoAbyssalEnv
from src.eval_client.adapters.registry import create_adapter


def evaluate_episode(env, adapter, seed, max_steps=400):
    """Run a policy closed loop; success and collision metrics come from the environment."""
    obs = env.reset(seed=seed)
    # Do not reveal task goal or obstacle positions to the policy at reset.
    adapter.reset({'task_id': env.instance.task_id, 'seed': seed})
    effort = 0.
    for step in range(max_steps):
        action = adapter.predict(obs)
        result = env.step(action)
        effort += float((action * action).sum()) * env.control_dt
        obs = result.obs
        if result.done:
            break
    return {'seed': seed, 'steps': step+1, 'success': bool(result.info['success']),
            'collision_steps': result.info['collision_count'],
            'terrain_collision_steps': result.info['terrain_collision_steps'],
            'object_collision_steps': result.info['object_collision_steps'],
            'outside_terrain_bounds': result.info['outside_terrain_bounds'],
            'goal_distance_m': result.info['goal_distance_m'], 'spl': result.info['spl'],
            'control_effort': effort}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, default=9999)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=360)
    parser.add_argument('--chrome', default='google-chrome')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    adapter = create_adapter({'type': 'xpolicy', 'host': args.host, 'port': args.port,
                              'protocol': 'ws', 'env_cfg_type': 'rov_3dof', 'action_dim': 3})
    env = MujocoAbyssalEnv(args.width, args.height, args.chrome)
    try:
        adapter.connect()
        print(json.dumps(evaluate_episode(env, adapter, args.seed, args.steps)))
    finally:
        adapter.close()
        env.close()


if __name__ == '__main__':
    main()
