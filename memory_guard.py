"""Recycle this benchmark's native worker pool before retained RAM exhausts the host."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import psutil


def recycle(coordinator, cap_gib, sample, log, previous_pid=None):
    if sample['pssBytes'] < cap_gib * 2**30:
        return previous_pid
    try:
        workers = coordinator.children()
        if not workers or any(worker.pid == previous_pid for worker in workers):
            return previous_pid
        victim = max(workers, key=lambda worker: worker.memory_info().rss)
        victim.terminate()
    except psutil.NoSuchProcess:
        return previous_pid
    log.write(json.dumps(dict(**sample, workerPid=victim.pid, triggeredAt=monotonic(),
                              thresholdGiB=cap_gib), separators=(',', ':')) + '\n')
    log.flush()
    return victim.pid


def attach(pid, output, cap_gib):
    coordinator = psutil.Process(pid)
    spec = (output / 'options.json').resolve()
    command = coordinator.cmdline()
    if command[-2:] != ['--worker', str(spec)]:
        raise ValueError('PID is not the coordinator of this benchmark attempt')
    deadline = json.loads(spec.read_text())['deadline']
    victim = None
    with (output / 'memory.jsonl').open() as memory, (output / 'memory-recycles.jsonl').open('a') as log:
        memory.seek(0, 2)
        while monotonic() < deadline and coordinator.is_running():
            old = memory.tell()
            line = memory.readline()
            if not line.endswith('\n'):
                memory.seek(old)
                sleep(0.2)
                continue
            victim = recycle(coordinator, cap_gib, json.loads(line), log, victim)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attach-pid', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recycle-pss-gib', type=float, required=True)
    args = parser.parse_args()
    if args.recycle_pss_gib <= 0:
        parser.error('PSS recycle threshold must be positive')
    attach(args.attach_pid, args.output, args.recycle_pss_gib)
