"""Yearly parity, price and timing fixtures, and recorded reference comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic
import warnings

import numpy as np

from common import load_history, signals
from grid import parameters
from tests.fixtures import REFERENCE, prior_fixture, protection_cases

ENGINES = ('backtesting', 'vectorbt')
LEGACY = json.loads((REFERENCE / 'correctness.json').read_text())
METRIC_TOLS = LEGACY['tolerances']
TRACE_TOLS = LEGACY['traceTolerances']
FILL_REFERENCES = json.loads((REFERENCE / 'fill_fingerprints.json').read_text())


def engine_for(engine):
    if engine == 'backtesting':
        from backtesting_py_benchmark import Benchmark
    else:
        from vectorbt_benchmark import Benchmark
    return Benchmark


def near(before, after, tolerances):
    if isinstance(before, str) or isinstance(after, str):
        return before == after
    rel, absolute = tolerances
    return math.isclose(before, after, rel_tol=rel, abs_tol=absolute)


def metric_differences(before, after, tolerances):
    return {field: [before[field], after[field]] for field, tol in tolerances.items()
            if not near(before[field], after[field], tol)}


def fill_differences(before, after):
    maxima = dict.fromkeys(TRACE_TOLS, 0.0)
    changed = 0
    first = None
    for index, (old, new) in enumerate(zip(before, after)):
        fields = [field for field in ('t', 'side', 'reason') if old[field] != new[field]]
        for field, tol in TRACE_TOLS.items():
            maxima[field] = max(maxima[field], abs(old[field] - new[field]))
            if not near(old[field], new[field], tol):
                fields.append(field)
        if fields:
            changed += 1
            if first is None:
                first = dict(index=index, fields=fields, before=old, after=new)
    if first is None and len(before) != len(after):
        index = min(len(before), len(after))
        first = dict(index=index, fields=['length'],
                     before=before[index] if len(before) > index else None,
                     after=after[index] if len(after) > index else None)
    return dict(counts=[len(before), len(after)], mismatches=changed + abs(len(before) - len(after)),
                first=first, maxAbsoluteDifferences=maxima)


def difference(before, after, exact=False):
    left, right = before['equity'], after['equity']
    tol = {field: [0, 0] for field in METRIC_TOLS} if exact else METRIC_TOLS
    return dict(fills=fill_differences(before['fills'], after['fills']),
                metrics=metric_differences(before['metrics'], after['metrics'], tol),
                maxMinuteEquityAbsoluteDifference=float(np.max(np.abs(left - right))),
                firstMinuteEquityMismatch=next((int(i) for i in np.flatnonzero(
                    ~np.isclose(left, right, rtol=1e-9, atol=1e-8))), None),
                minuteEquityBitwiseEqual=np.array_equal(left.view(np.uint64), right.view(np.uint64)))


def fill_fingerprint(fills):
    hashed = hashlib.sha256()
    for fill in fills:
        hashed.update(f"{fill['t']} {fill['side']} {round(fill['price'] * 100000)}\n".encode('ascii'))
    return dict(executions=len(fills), sha256=hashed.hexdigest())


def digests(row):
    return dict(equitySha256=hashlib.sha256(row['equity'].astype('<f8').tobytes()).hexdigest(),
                fillsSha256=hashlib.sha256(json.dumps(row['fills'], sort_keys=True).encode()).hexdigest())


def details(output, name, row):
    with (output / (name + '.fills.jsonl')).open('w') as file:
        for fill in row['fills']:
            file.write(json.dumps(fill, separators=(',', ':')) + '\n')
    np.save(output / (name + '.equity.npy'), row['equity'])


def check_protection():
    result = {}
    configured = [(0, parameters(0))]
    old_history = prior_fixture()
    old_signal = signals(np.rint(old_history[:, 4] * 100).astype('int64'), int(old_history[0, 0]), 1, 5, 6)
    archived = json.loads((REFERENCE / 'protection-fixture.json').read_text())
    for name in ENGINES:
        engine = engine_for(name)
        prior = engine(old_history).run(configured, old_signal, details=True)[0][0]
        assert not metric_differences(archived['controls'][0]['metrics'][name], prior['metrics'], METRIC_TOLS)
        for scenario in archived['scenarios'].values():
            for old_fill in scenario['executions'][name]:
                found = [fill for fill in prior['fills'] if (fill['t'], fill['side']) == (old_fill['t'], old_fill['side'])]
                assert len(found) == 1 and not fill_differences([old_fill], found)['mismatches']
        scenarios = {}
        for case, history, signal, expected in protection_cases():
            row = engine(history).run(configured, np.array(signal, dtype=np.int8), details=True)[0][0]
            stamps = history[:, 0].astype('int64') + 60
            actual = [(fill['t'], fill['side'], fill['reason'], round(fill['price'], 8)) for fill in row['fills']]
            assert actual == [(int(stamps[minute]), side, reason, price)
                              for minute, side, reason, price in expected], (name, case, actual)
            if case == 'entry_on_final_close':
                assert row['metrics']['baseBalance'] > 0 and row['metrics']['trades'] == 0
            scenarios[case] = dict(fills=row['fills'], metrics=row['metrics'], minuteEquity=row['equity'].tolist())
            if case == 'take_at_exact_cent' and name == 'backtesting':
                old = engine(history, legacy=True).run(configured, np.array(signal, dtype=np.int8), details=True)[0][0]
                assert len(old['fills']) == 1
                scenarios[case]['legacyFills'] = old['fills']
        result[name] = dict(previousFixture=dict(fills=prior['fills'], metrics=prior['metrics'],
                                                 minuteEquity=prior['equity'].tolist()), scenarios=scenarios)
    return result


def evaluate_control(name, item, history, engines, output):
    config_id, params = item['id'], tuple(item['params'])
    assert params == parameters(config_id)
    cents = np.rint(history[:, 4] * 100).astype('int64')
    signal = signals(cents, int(history[0, 0]), *params[:3])
    timings, rows = {}, {}
    for variant, engine in engines.items():
        begin = monotonic()
        records, simulation, collection = engine.run([(config_id, params)], signal, details=True)
        timings[variant] = dict(wallSeconds=monotonic() - begin, simulationSeconds=simulation,
                                collectionSeconds=collection)
        rows[variant] = records[0]
    before, after = rows['legacy'], rows['optimized']
    parity = difference(before, after, exact=True)
    if name == 'vectorbt':
        assert (not parity['metrics'] and parity['minuteEquityBitwiseEqual']
                and before['fills'] == after['fills']), (config_id, parity)
    prior = next(row for row in LEGACY['controls'] if row['id'] == config_id)
    reference = {label: metric_differences(value, after['metrics'], METRIC_TOLS)
                 for label, value in prior['metrics'].items()}
    baseline_ref = metric_differences(prior['metrics'][name], before['metrics'], METRIC_TOLS)
    assert not baseline_ref, (name, config_id, baseline_ref)
    fingerprint = fill_fingerprint(before['fills'])
    assert fingerprint == FILL_REFERENCES[name][str(config_id)], (name, config_id, fingerprint)
    details(output, f'{name}-{config_id}', after)
    return dict(metrics=after['metrics'], legacyMetrics=before['metrics'], digests=digests(after), timings=timings,
                legacyVsOptimized=parity, archivedMetricDifferences=reference,
                legacyFillFingerprint=fingerprint)


def make_engines(name, history):
    engine = engine_for(name)
    return {variant: engine(history, legacy=variant == 'legacy') for variant in ('optimized', 'legacy')}


def read_detail(output, name, config_id, metrics):
    prefix = output / f'{name}-{config_id}'
    fills = [json.loads(line) for line in prefix.with_suffix('.fills.jsonl').read_text().splitlines()]
    return dict(fills=fills, equity=np.load(prefix.with_suffix('.equity.npy')), metrics=metrics)


def single_backtesting(path, output, config_id):
    from measure import count_broker_warning
    warnings.showwarning = count_broker_warning
    history = load_history(path)
    row = dict(id=config_id, params=parameters(config_id))
    result = evaluate_control('backtesting', row, history, make_engines('backtesting', history), output)
    print(json.dumps(result))


def yearly(path, output):
    selection = json.loads((REFERENCE / 'controls.json').read_text())
    reference_errors = []
    for item in selection:
        config_id = item['id']
        command = [sys.executable, '-X', 'faulthandler', __file__, '--data', str(path), '--output', str(output),
                   '--backtesting-control', str(config_id)]
        for attempt in range(3):
            run = subprocess.run(command, stdout=subprocess.PIPE, text=True)
            if run.returncode == 0:
                break
            reference_errors.append(dict(id=config_id, attempt=attempt, returncode=run.returncode))
            if run.returncode > 0:
                run.check_returncode()
        run.check_returncode()
        item['engines'] = dict(backtesting=json.loads(run.stdout))

    history = load_history(path)
    engines = make_engines('vectorbt', history)
    for engine in engines.values():
        engine.warm_jit(history, 1)
    for item in selection:
        config_id = item['id']
        item['engines']['vectorbt'] = evaluate_control('vectorbt', item, history, engines, output)
        backtesting, vectorbt = (read_detail(output, name, config_id, item['engines'][name]['metrics'])
                                for name in ENGINES)
        item['backtestingVsVectorbt'] = difference(backtesting, vectorbt)
    for name in ENGINES:
        for scenario in LEGACY['scenarios'].values():
            config_id = scenario['id']
            summaries = next(row for row in selection if row['id'] == config_id)['engines'][name]
            row = read_detail(output, name, config_id, summaries['metrics'])
            orders = scenario.get('executions', {}).get(name, [scenario['lastFill'][name]] if 'lastFill' in scenario else [])
            for order in orders:
                actual = [fill for fill in row['fills'] if (fill['t'], fill['side']) == (order['t'], order['side'])]
                assert len(actual) == 1 and not fill_differences([order], actual)['mismatches']
            if 'lastFill' in scenario:
                assert row['fills'][-1] == actual[0]
                assert near(row['metrics']['baseBalance'], scenario['metrics'][name]['baseBalance'],
                            METRIC_TOLS['baseBalance'])
    return selection, reference_errors


def run_artifact(path):
    with path.open() as file:
        return {row['id']: row['metrics'] for row in map(json.loads, file)}


def overlap(paths):
    runs = {str(path): run_artifact(path) for path in paths}
    common_ids = set.intersection(*(set(rows) for rows in runs.values()))
    assert common_ids, 'No common ID'
    reference = next(iter(runs.values()))
    different = {path: [config_id for config_id in sorted(common_ids) if rows[config_id] != reference[config_id]]
                 for path, rows in runs.items()}
    return dict(overlap=len(common_ids), metricDifferences=different)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/history.bin'))
    parser.add_argument('--output', type=Path, default=Path('results/raw/controls'))
    parser.add_argument('--fixtures-only', action='store_true')
    parser.add_argument('--overlap', type=Path, nargs='+')
    parser.add_argument('--backtesting-control', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.overlap:
        result = overlap(args.overlap)
        print(json.dumps(result, indent=2))
        if any(result['metricDifferences'].values()):
            raise SystemExit('Parallel/batch result changed')
        return
    warnings.filterwarnings('once', message=r'Some trades remain open.*')
    warnings.filterwarnings('once', message=r'time=\d+: Broker canceled.*')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.backtesting_control is not None:
        single_backtesting(args.data, args.output, args.backtesting_control)
        return
    results = dict(protection=check_protection())
    if not args.fixtures_only:
        results['controls'], results['controlRetries'] = yearly(args.data, args.output)
    (args.output / 'correctness.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
