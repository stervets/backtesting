"""Run the tuning, timed series and fixed selection on the same host, in sequence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

from compare import overlap
from download_data import verify


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def measure(root, mode, engine, workers, batch, seconds, *flags, memory_limit=None):
    output = root / f'{mode}-{engine}-p{workers}-b{batch}'
    summary = output / 'summary.json'
    log = root / f'{output.name}.log'
    command = [sys.executable, 'measure.py', engine, '--workers', str(workers), '--batch', str(batch),
               '--seconds', str(seconds), '--output', str(output), *flags]
    if memory_limit is not None:
        command += ['--memory-limit-gib', str(memory_limit)]
    startup_failures = []
    if mode == 'tune' and summary.is_file():
        result = json.loads(summary.read_text())
        if result['exitCode'] == 0 and result['requestedSeconds'] == seconds:
            print(f"Using the completed trial in {output}", flush=True)
            return result, output
    for attempt in range(3):
        print(f'{mode}: {engine}, {workers} processes, batch {batch}, up to {seconds} s', flush=True)
        if not summary.is_file():
            with log.open('w') as file:
                run = subprocess.run(command, stdout=file, stderr=file)
            if not summary.is_file():
                run.check_returncode()
        result = json.loads(summary.read_text())
        if result['exitCode'] == 0:
            break
        if result['exitCode'] > 0 or result['completed'] or 'pool' in result['setupMilestonesSeconds']:
            raise RuntimeError(f'Benchmark process failed after starting work. See {log}')
        failed_path = output.with_name(f'{output.name}-startup-failure-{attempt + 1}')
        output.rename(failed_path)
        log.rename(failed_path.with_suffix('.log'))
        startup_failures.append(result)
        print(f"Startup failed with {result['exitCode']} after {result['wallSeconds']:.3f} s. "
              f"Saved {failed_path.name}.", flush=True)
    else:
        raise RuntimeError(f'Benchmark process repeatedly failed during startup: {engine}')
    if startup_failures:
        result['startupFailures'] = startup_failures
        write(summary, result)
    print(f"{result['completed']} configs, {result['perSecond']:.3f} config/s, "
          f"{result['peakPssBytes']/2**30:.2f} GiB peak PSS, {result['failedTaskAttempts']} failed attempts",
          flush=True)
    return result, output


def pick(candidates):
    # Use the lower peak PSS if rates are within 3% of the fastest measured candidate.
    highest = max(row[0]['perSecond'] for row in candidates)
    return min((row for row in candidates if row[0]['perSecond'] >= 0.97 * highest),
               key=lambda row: row[0]['peakPssBytes'])


def tune(root, engines, guard):
    if 'backtesting' in engines:
        logical = len(os.sched_getaffinity(0))
        backtesting = [measure(root, 'tune', 'backtesting', n, 1, 55, '--limit', '420', memory_limit=guard)
                       for n in (1, 8, 16, 24, 32) if n <= logical]
        save_tuning(root, 'backtesting', backtesting)
    if 'vectorbt' in engines:
        tune_vectorbt(root, guard)


def tune_vectorbt(root, guard):
    logical = len(os.sched_getaffinity(0))
    singles = [measure(root, 'tune', 'vectorbt', 1, b, 40, '--limit', '10080', memory_limit=guard)
               for b in (8, 16, 32, 64)]
    best_batch = pick(singles)[0]['batch']
    vectorbt = [*singles]
    # Bound trials from the observed one-worker footprint and current available memory.
    one = next(row[0] for row in singles if row[0]['batch'] == best_batch)
    for n in (2, 4, 8, 16, 24, 32):
        if n <= logical and n * one['peakPssBytes'] < 0.7 * psutil.virtual_memory().available:
            vectorbt.append(measure(root, 'tune', 'vectorbt', n, best_batch, 40, '--limit', '10080', memory_limit=guard))
    multi = pick([row for row in vectorbt if row[0]['workers'] > 1] or singles)[0]
    for batch in (8, 16, 32, 64):
        one = next(row[0] for row in singles if row[0]['batch'] == batch)
        workers = multi['workers']
        if batch != best_batch and workers > 1 and workers * one['peakPssBytes'] < 0.7 * psutil.virtual_memory().available:
            vectorbt.append(measure(root, 'tune', 'vectorbt', workers, batch, 40, '--limit', '10080', memory_limit=guard))
    save_tuning(root, 'vectorbt', vectorbt)


def save_tuning(root, name, candidates):
    chosen, _ = pick(candidates)
    write(root / f'tuning-{name}.json',
          dict(chosen=dict(workers=chosen['workers'], batch=chosen['batch']),
               trials=[trial for trial, _ in candidates]))
    validation = overlap([folder / 'completed.jsonl' for _, folder in candidates])
    write(root / f'tuning-parity-{name}.json', validation)
    if any(validation['metricDifferences'].values()):
        raise RuntimeError(f'Changed metrics across worker counts or batch sizes: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/raw/study'))
    parser.add_argument('--stage', choices=('all', 'tune', 'main', 'fixed'), default='all')
    parser.add_argument('--engine', choices=('backtesting', 'vectorbt'))
    parser.add_argument('--memory-limit-gib', type=float)
    parser.add_argument('--recycle-pss-gib', type=float)
    args = parser.parse_args()
    engines = (args.engine,) if args.engine else ('backtesting', 'vectorbt')
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if not verify(Path('data/history.bin'))['matches']:
        raise ValueError('Snapshot checksum mismatch')
    failures = []
    if args.stage in ('all', 'tune'):
        for name in engines:
            try:
                tune(root, (name,), args.memory_limit_gib)
            except (OSError, RuntimeError, AssertionError, subprocess.CalledProcessError) as error:
                failures.append(('tune', name, error))
    for mode in ('main', 'fixed'):
        if args.stage not in ('all', mode):
            continue
        for name in engines:
            try:
                run_series(root, name, mode, args)
            except (OSError, RuntimeError, AssertionError, subprocess.CalledProcessError) as error:
                failures.append((mode, name, error))
    for mode, name, error in failures:
        print(f'{mode} failed for {name}: {error!r}', file=sys.stderr)
    if failures:
        raise SystemExit(1)


def run_series(root, name, mode, args):
    chosen = json.loads((root / f'tuning-{name}.json').read_text())['chosen']
    flags = ('--selection', 'fixed_selection.json', '--retries', '4') if mode == 'fixed' else ()
    if name == 'vectorbt' and args.recycle_pss_gib:
        flags += ('--recycle-pss-gib', str(args.recycle_pss_gib))
    result, folder = measure(root, mode, name, chosen['workers'], chosen['batch'], 1800, *flags,
                             memory_limit=args.memory_limit_gib)
    write(root / f'{mode}-{name}.json', result)
    sources = [root / f"tune-{name}-p{chosen['workers']}-b{chosen['batch']}" / 'completed.jsonl',
               folder / 'completed.jsonl']
    validation = overlap(sources)
    write(root / f'{mode}-parity-{name}.json', validation)
    if any(validation['metricDifferences'].values()):
        raise RuntimeError(f'Changed metrics between tuning and {mode}: {name}')
    if mode == 'fixed' and (result['completed'] != 1280 or
                            any(group['completed'] != 256 for group in result['groups'].values())):
        raise RuntimeError(f'Incomplete fixed selection: {result["completed"]} of 1280')


if __name__ == '__main__':
    main()
