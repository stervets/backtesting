"""Measure an isolated process tree and retain only fully written results."""
import argparse
import collections
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from itertools import batched, groupby
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import warnings

from grid import GRID, METRICS, parameters

CLOCK = time.monotonic
ROOT = Path(__file__).resolve().parent
warning_counts = collections.Counter()
original_showwarning = warnings.showwarning


def count_broker_warning(message, category, filename, lineno, file=None, line=None):
    text = str(message)
    if text.startswith('Some trades remain open'):
        warning_counts['openPositionAtEnd'] += 1
    elif 'Broker canceled' in text and 'insufficient margin' in text:
        warning_counts['insufficientMargin'] += 1
    else:
        original_showwarning(message, category, filename, lineno, file, line)



def batches(ids, size):
    for _, pair in groupby(((i, parameters(i)) for i in ids), key=lambda item: item[1][:3]):
        yield from batched(pair, size)


def simulate(batch):
    global previous_pair, previous_signal
    warning_counts.clear()
    begin = CLOCK()
    pair = batch[0][1][:3]
    if pair != previous_pair:
        previous_signal = signals(close_cents, first_open, *pair)
        previous_pair = pair
    prepared = CLOCK()
    rows, simulation, metrics = benchmark.run(batch, previous_signal)
    return rows, (prepared - begin, simulation, metrics), dict(warning_counts)


def init_worker():
    warnings.showwarning = count_broker_warning
    warnings.filterwarnings('always', message=r'Some trades remain open.*')
    warnings.filterwarnings('always', message=r'time=\d+: Broker canceled.*')


def record(file, value):
    file.write(json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n')
    file.flush()


def worker(options_path):
    options = json.loads(options_path.read_text())
    out = options_path.parent
    deadline = options['deadline']
    with (out / 'events.jsonl').open('w') as events:
        launched = CLOCK()
        record(events, dict(event='python', at=launched))
        global signals, close_cents, first_open, benchmark, previous_pair
        import numpy as np
        from common import load_history, signals
        if options['engine'] == 'backtesting':
            from backtesting_py_benchmark import Benchmark
        else:
            from vectorbt_benchmark import Benchmark
        record(events, dict(event='imports', at=CLOCK()))
        history = load_history(options['data'])
        benchmark = Benchmark(history)
        close_cents = np.rint(history[:, 4] * 100).astype(np.int64)
        first_open = int(history[0, 0])
        previous_pair = None
        record(events, dict(event='input', at=CLOCK()))
        if options['engine'] == 'vectorbt':
            benchmark.warm_jit(history, options['batch'])
            record(events, dict(event='jit', at=CLOCK()))
        if CLOCK() >= deadline:
            return
        context = mp.get_context('fork')
        pending = {}
        pool = None
        with (out / 'metrics.jsonl').open('w') as results:
            try:
                for label, bounds in options['ranges'].items():
                    fresh = batches(range(*bounds), options['batch'])
                    retry = collections.deque()
                    record(events, dict(event='group-start', at=CLOCK(), group=label))
                    while CLOCK() < deadline:
                        new_pool = pool is None
                        if new_pool:
                            pool = ProcessPoolExecutor(max_workers=options['workers'], mp_context=context,
                                                       initializer=init_worker)
                        broken = False
                        while len(pending) < options['workers'] and CLOCK() < deadline:
                            attempt, batch = retry.popleft() if retry else (0, next(fresh, None))
                            if batch is None:
                                break
                            try:
                                future = pool.submit(simulate, batch)
                            except BrokenProcessPool:
                                retry.appendleft((attempt, batch))
                                broken = True
                                break
                            if new_pool:
                                record(events, dict(event='pool', at=CLOCK()))
                                new_pool = False
                            pending[future] = (attempt, batch)
                        if not pending and not broken:
                            break
                        ready = set()
                        if not broken:
                            ready, _ = wait(pending, max(0, deadline - CLOCK()), FIRST_COMPLETED)
                            broken = any(isinstance(future.exception(), BrokenProcessPool) for future in ready)
                        exit_codes = []
                        if broken:
                            processes = tuple(pool._processes.values())
                            pool.shutdown(wait=True, cancel_futures=True)
                            pool = None
                            exit_codes = [process.exitcode for process in processes if process.exitcode]
                            ready = tuple(pending)
                            record(events, dict(event='pool-broken', at=CLOCK(), exitCodes=exit_codes))
                        for future in ready:
                            attempt, batch = pending.pop(future)
                            try:
                                rows, phases, task_warnings = future.result()
                            except Exception as error:
                                record(events, dict(event='task-error', at=CLOCK(), attempt=attempt,
                                                    ids=[item[0] for item in batch],
                                                    error=traceback.format_exception_only(error)[-1].strip(),
                                                    workerExitCodes=exit_codes))
                                if attempt < options['retries']:
                                    retry.append((attempt + 1, batch))
                                continue
                            writing = CLOCK()
                            if writing >= deadline:
                                continue
                            record(results, rows)
                            saved = CLOCK()
                            record(events, dict(event='saved', at=saved, ids=[row['id'] for row in rows],
                                                phases=phases, write=saved - writing, group=label,
                                                warnings=task_warnings))
                    record(events, dict(event='group-end', at=CLOCK(), group=label))
                    if CLOCK() >= deadline:
                        break
            finally:
                record(events, dict(event='stopping', at=CLOCK(), pending=len(pending)))
                if pool is not None:
                    if pending and CLOCK() >= deadline:
                        # CPython 3.12 has no public terminate_workers(). These are this pool's children.
                        for process in tuple(pool._processes.values()):
                            if process.is_alive():
                                process.terminate()
                    pool.shutdown(wait=True, cancel_futures=True)
                record(events, dict(event='stopped', at=CLOCK()))


def read_lines(path):
    if not path.exists():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.endswith('\n')]


def collect(out, options, peak, cpu, ended, code):
    events = read_lines(out / 'events.jsonl')
    batches_written = read_lines(out / 'metrics.jsonl')
    rows = {row['id']: row for batch in batches_written for row in batch}
    assert sum(map(len, batches_written)) == len(rows)
    deadline, start = options['deadline'], options['start']
    group_counts = collections.Counter()
    ids, committed = set(), []
    phases = collections.Counter()
    broker_warnings = collections.Counter()
    for entry in events:
        if entry['event'] != 'saved' or entry['at'] > deadline:
            continue
        group_counts[entry['group']] += len(entry['ids'])
        broker_warnings.update(entry['warnings'])
        for index, name in enumerate(('signals', 'simulation', 'metrics')):
            phases[name] += entry['phases'][index]
        phases['write'] += entry['write']
        for config_id in entry['ids']:
            assert config_id not in ids
            assert list(rows[config_id]['metrics']) == METRICS
            ids.add(config_id)
            committed.append(rows[config_id])
    with (out / 'completed.jsonl').open('w') as file:
        for row in sorted(committed, key=lambda row: row['id']):
            file.write(json.dumps(row, separators=(',', ':')) + '\n')
    ranges = []
    for _, group in groupby(enumerate(sorted(ids)), key=lambda item: item[1] - item[0]):
        values = [config_id for _, config_id in group]
        ranges.append([values[0], values[-1] + 1])
    last = {entry['event']: entry['at'] for entry in events}
    stopping = last.get('stopping', ended)
    stopped = last.get('stopped', ended)
    wall = min(deadline, ended) - start
    groups = {}
    for label in options['ranges']:
        group_events = {item['event']: item['at'] for item in events if item.get('group') == label}
        if 'group-start' in group_events:
            seconds = min(deadline, group_events.get('group-end', ended)) - group_events['group-start']
            groups[label] = dict(completed=group_counts[label], wallSeconds=seconds,
                                 perSecond=group_counts[label] / seconds if seconds > 0 else 0)
    milestones = {}
    for entry in events:
        if entry['event'] in ('python', 'imports', 'input', 'jit', 'pool'):
            milestones.setdefault(entry['event'], entry['at'] - start)
    log = (out / 'stderr.log').read_text(errors='replace').splitlines()
    task_errors = [event for event in events if event['event'] == 'task-error']
    recovered = {config_id for error in task_errors for config_id in error['ids'] if config_id in ids}
    error_ids = {config_id for error in task_errors for config_id in error['ids']}
    return dict(engine=options['engine'], workers=options['workers'], batch=options['batch'],
                requestedSeconds=deadline - start, wallSeconds=wall, elapsedWithShutdown=ended - start,
                stopSeconds=max(0.0, stopped - stopping), supervisorReapSeconds=max(0.0, ended - stopped),
                exitCode=code,
                completed=len(ids), completedIdRanges=ranges, perSecond=len(ids) / wall,
                cpuSeconds=cpu, meanCpuCores=cpu / (ended - start),
                cpuPercentOfAvailable=100 * cpu / ((ended - start) * len(os.sched_getaffinity(0))),
                peakPssBytes=peak[0], peakRssBytes=peak[1], setupMilestonesSeconds=milestones,
                summedCompletedTaskPhaseSeconds=dict(phases), groups=groups,
                brokerWarningsInCompletedTasks=dict(broker_warnings),
                failedTaskAttempts=len(task_errors),
                poolFailures=[event for event in events if event['event'] == 'pool-broken'],
                recoveredIds=sorted(recovered),
                failedIdsWithoutResult=sorted(error_ids - ids), taskErrors=task_errors,
                stderrLineCount=len(log), stderrExamples=list(dict.fromkeys(line for line in log if line.strip()))[:20])


def run(args):
    import psutil
    from memory_guard import recycle

    out = args.output.resolve()
    out.mkdir(parents=True)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    env['PYTHONFAULTHANDLER'] = '1'
    env['PYTHONNOUSERSITE'] = '1'
    cache = out / 'numba-cache'
    cache.mkdir()
    env['NUMBA_CACHE_DIR'] = str(cache)
    ranges = (json.loads(args.selection.read_text())['ranges'] if args.selection else
              {'canonical': [0, args.limit or GRID['count']]})
    for start_id, end_id in ranges.values():
        if not 0 <= start_id < end_id <= GRID['count']:
            raise ValueError(f'Invalid selection: {start_id}:{end_id}')
    ordered_ranges = sorted(ranges.values())
    if any(left[1] > right[0] for left, right in zip(ordered_ranges, ordered_ranges[1:])):
        raise ValueError('Selection contains duplicate configuration IDs')
    start = CLOCK()
    options = dict(engine=args.engine, workers=args.workers, batch=args.batch, start=start,
                   deadline=start + args.seconds, ranges=ranges, data=str(args.data.resolve()), retries=args.retries)
    spec = out / 'options.json'
    spec.write_text(json.dumps(options))
    peak = [0, 0]
    memory_stop = None
    previous_victim = None
    recycle_file = out / 'memory-recycles.jsonl'
    recycle_context = recycle_file.open('w') if args.recycle_pss_gib else nullcontext(None)
    with ((out / 'stderr.log').open('w') as log,
          (out / 'memory.jsonl').open('w') as memory_log,
          recycle_context as recycle_log):
        child = subprocess.Popen([sys.executable, __file__, '--worker', str(spec)],
                                 env=env, stdout=log, stderr=log, start_new_session=True)
        proc = psutil.Process(child.pid)
        next_sample = start
        killed = False
        try:
            while True:
                pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                if pid:
                    child.returncode = os.waitstatus_to_exitcode(status)
                    break
                now = CLOCK()
                if now >= options['deadline'] + 4 and not killed:
                    os.killpg(child.pid, signal.SIGKILL)
                    killed = True
                if now >= next_sample:
                    pss, rss = 0, 0
                    for process in [proc, *proc.children(recursive=True)]:
                        try:
                            memory = process.memory_full_info()
                        except psutil.NoSuchProcess:
                            continue
                        pss += memory.pss
                        rss += memory.rss
                    peak = [max(peak[0], pss), max(peak[1], rss)]
                    sample = dict(seconds=now - start, pssBytes=pss, rssBytes=rss)
                    record(memory_log, sample)
                    if args.memory_limit_gib and pss > args.memory_limit_gib * 2**30 and not killed:
                        memory_stop = now - start
                        os.killpg(child.pid, signal.SIGKILL)
                        killed = True
                    elif recycle_log and not killed and now < options['deadline']:
                        previous_victim = recycle(proc, args.recycle_pss_gib, sample, recycle_log, previous_victim)
                    next_sample = now + 0.75
                time.sleep(0.05)
        finally:
            if child.returncode is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
    report = collect(out, options, peak, usage.ru_utime + usage.ru_stime, CLOCK(), child.returncode)
    if args.recycle_pss_gib:
        report['memoryRecycleThresholdGiB'] = args.recycle_pss_gib
        report['memoryRecycles'] = read_lines(recycle_file)
    if memory_stop is not None:
        report['reason'] = 'PSS guard'
        report['memoryStopSeconds'] = memory_stop
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if child.returncode:
        raise SystemExit(f'Benchmark process exited with {child.returncode}. See {out / "stderr.log"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=('backtesting', 'vectorbt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/history.bin')
    parser.add_argument('--seconds', type=float, default=1800)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--memory-limit-gib', type=float)
    parser.add_argument('--recycle-pss-gib', type=float)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument('--limit', type=int)
    subset.add_argument('--selection', type=Path)
    args = parser.parse_args()
    if min(args.workers, args.batch, args.seconds) <= 0:
        parser.error('Workers, batch size and seconds must be positive')
    if args.retries < 0:
        parser.error('Retries cannot be negative')
    if args.memory_limit_gib is not None and args.memory_limit_gib <= 0:
        parser.error('PSS guard must be positive')
    if args.recycle_pss_gib is not None and (args.recycle_pss_gib <= 0 or
            (args.memory_limit_gib and args.recycle_pss_gib >= args.memory_limit_gib)):
        parser.error('PSS recycle threshold must be positive and below the hard limit')
    if args.engine == 'backtesting' and args.batch != 1:
        parser.error('Backtesting.py calls Backtest.run() once per configuration')
    if args.limit is not None and not 0 < args.limit <= GRID['count']:
        parser.error('Limit is outside the grid')
    run(args)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(Path(sys.argv[2]))
    else:
        main()
