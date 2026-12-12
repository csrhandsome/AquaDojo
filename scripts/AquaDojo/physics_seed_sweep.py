"""Run resumable, individually archived physics-only stage preflights."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / 'scripts/AquaDojo/collect_long_route_pilot.py'


def run_one(task, seed, folder, revision):
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob(f'{task}_seed{seed}_attempt*.json'))
    if existing:
        return
    attempt = len(existing) + 1
    command = [sys.executable, str(PILOT), '--task', task, '--seed', str(seed),
               '--output', str(folder / 'unused.mp4'), '--physics-only', '--verify-stages', '--assume-visible']
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    record = {'task': task, 'seed': seed, 'attempt': attempt, 'revision': revision,
              'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'returncode': proc.returncode, 'stderr': proc.stderr, 'result': None}
    if proc.returncode == 0:
        try:
            record['result'] = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            record['error'] = 'invalid result JSON'
    else:
        record['error'] = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else 'process failed'
    path = folder / f'{task}_seed{seed}_attempt{attempt}.json'
    with path.open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print(f'{task} seed {seed}: ' + (str(record['result']['route_completed']) if record['result'] else record.get('error', 'error')), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(50)))
    p.add_argument('--tasks', nargs='+', default=[f'T{i:02d}' for i in range(1, 21)])
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if args.workers < 1 or any(s < 0 for s in args.seeds) or any(t not in {f'T{i:02d}' for i in range(1, 21)} for t in args.tasks):
        p.error('invalid workers, seeds, or tasks')
    # Include local modifications and untracked source files in the identity.
    digest = hashlib.sha256()
    for base in ('env', 'task', 'scripts/AquaDojo'):
        for path in sorted((ROOT / base).rglob('*.py')):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    revision = {'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                'source_sha256': digest.hexdigest()}
    folder = args.output_dir / revision['source_sha256']
    pairs = list(dict.fromkeys((task, seed) for task in args.tasks for seed in args.seeds))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, task, seed, folder, revision) for task, seed in pairs]
        for future in concurrent.futures.as_completed(futures):
            future.result()


if __name__ == '__main__':
    main()
