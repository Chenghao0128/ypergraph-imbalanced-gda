"""Two CPU workers, bounded jobs and separate logs; resume completed results."""
import argparse
import concurrent.futures
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def launch(job):
    source, target, setting, seed = job
    result = ROOT/'baseline_diagnosis'/f'{source}_to_{target}_if20_seed{seed}_{setting}.json'
    if result.exists():
        return job
    logs = ROOT / 'baseline_diagnosis' / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f'{source}_to_{target}_seed{seed}_{setting}.log'
    with log.open('w', encoding='utf8') as stream:
        completed = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'diagnose_baseline.py'),
                                    '--source', source, '--target', target, '--setting', setting,
                                    '--seed', str(seed), '--threads', '2'],
                                   stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f'{job} failed: {log.read_text(encoding="utf8")[-3000:]}')
    return job


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', nargs='+', default=['acm:citation', 'dblp:acm'])
    parser.add_argument('--settings', nargs='+', default=['full', 'source_only', 'no_entropy', 'no_adversary'])
    parser.add_argument('--seed', type=int, default=200)
    args = parser.parse_args()
    jobs = [(s, t, setting, args.seed) for setting in args.settings
            for s, t in [pair.split(':') for pair in args.pairs]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(launch, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            print('COMPLETE', future.result(), flush=True)
