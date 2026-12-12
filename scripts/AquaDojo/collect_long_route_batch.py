"""Collect v2 candidate-route MP4s; results are not benchmark scores."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--verify-stages', action='store_true')
    parser.add_argument('--tasks', nargs='+', default=[f'T{i:02d}' for i in range(1, 21)])
    args = parser.parse_args()
    if any(t not in {f'T{i:02d}' for i in range(1, 21)} for t in args.tasks):
        parser.error('tasks must be T01 through T20')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / f'batch_seed{args.seed}.json'
    outcomes = json.loads(manifest.read_text()) if manifest.exists() else {}
    for task in args.tasks:
        output = args.output_dir / f'{task}_seed{args.seed}.mp4'
        metadata = output.with_suffix('.json')
        if output.exists() or metadata.exists():
            print(f'{task}: existing output, skipped', flush=True)
            continue
        print(f'{task}: rendering', flush=True)
        script = Path(__file__).with_name('collect_long_route_pilot.py')
        command = [sys.executable, str(script), '--task', task, '--seed', str(args.seed), '--output', str(output)]
        if args.verify_stages:
            command.append('--verify-stages')
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            outcomes[task] = {'error': result.stderr.strip(), 'returncode': result.returncode}
            if output.exists():
                output.rename(output.with_suffix('.partial.mp4'))
        else:
            outcomes[task] = json.loads(result.stdout.strip().splitlines()[-1])
        manifest.write_text(json.dumps(outcomes, indent=2) + '\n')
        if result.returncode:
            status = 'error'
        elif args.verify_stages:
            status = (f'stages={outcomes[task]["stages_reached"]}/{outcomes[task]["stages_required"]}, '
                      f'conditions met={outcomes[task]["stage_conditions_met"]}')
        else:
            status = f'route completed={outcomes[task]["route_completed"]}'
        print(f'{task}: {status}', flush=True)


if __name__ == '__main__':
    main()
