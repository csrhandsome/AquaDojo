"""Record the turning canyon task with actual direction-gate stage checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from env.backends.mujoco_env import MujocoAbyssalEnv
from env.planner_manager.planar_navigation import PathFollower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=180)
    parser.add_argument('--chrome', default='google-chrome')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = MujocoAbyssalEnv(args.width, args.height, args.chrome)
    writer = None
    try:
        obs = env.reset(task='canyon_pilot', seed=args.seed)
        first = obs.vision['front_rgb']['color']
        if int(first.max()) - int(first.min()) < 2:
            raise RuntimeError('WebGPU returned a uniform frame')
        follower = PathFollower(env.instance.start_pos, env.instance.waypoints, lookahead=1.3)
        writer = imageio.get_writer(str(args.output), fps=20, codec='libx264', macro_block_size=1)
        for step in range(env.instance.max_steps):
            writer.append_data(obs.vision['front_rgb']['color'])
            result = env.step(follower.predict(obs))
            obs = result.obs
            if result.done:
                break
        writer.close()
        writer = None
        info = {k: v for k, v in result.info.items() if k != 'applied_wrench'}
        report = {'task': 'T01', 'seed': args.seed, 'output': str(args.output), 'frames': step+1,
                  'duration_s': (step+1)/20, 'path_length_m': env.path_length,
                  'start_pos': env.instance.start_pos, 'goal_pos': env.instance.goal_pos,
                  'waypoints': env.instance.waypoints, 'instruction': env.instance.language_instruction,
                  'objects': [vars(o) for o in env.instance.objects],
                  'randomization': {'turbidity': env.instance.turbidity,
                                    'light_intensity': env.instance.light_intensity,
                                    'current_mps': env.instance.current_mps,
                                    'camera_offset': env.instance.camera_offset,
                                    'camera_yaw': env.instance.camera_yaw},
                  'limitations': ['native collision proxies are approximations',
                                  'kelp, small decorations, and dynamic assets are not collision-covered',
                                  'stage completion is not a fully validated benchmark success'], **info}
        args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == '__main__':
    main()
