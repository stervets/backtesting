"""Ablation of index, OHLC reads and allocations on the same eight portfolios."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import vectorbt as vbt
from vectorbt.portfolio.enums import Direction

from common import load_history, signals
from grid import CAPITAL, parameters
from vectorbt_benchmark import legacy_orders, numeric_value, orders


def variant(candles, index, callback, signal, stops, takes, bounded, numeric):
    close_values = np.broadcast_to(candles[:, 3:4], (len(candles), len(stops)))
    close = pd.DataFrame(close_values, index=index)
    max_orders = max(1, 2 * np.count_nonzero(signal > 0) * len(stops)) if bounded else None
    start = monotonic()
    portfolio = vbt.Portfolio.from_order_func(
        close, callback, candles, signal, stops, takes, flexible=True, init_cash=CAPITAL,
        freq='1min', max_orders=max_orders, fillna_close=not bounded,
    )
    portfolio_at = monotonic()
    if numeric:
        value, assets, cash = numeric_value(portfolio, close_values)
        value_at = balances_at = monotonic()
    else:
        value = np.asarray(portfolio.value())
        value_at = monotonic()
        assets = np.asarray(portfolio.assets(direction=Direction.Both))[-1]
        cash = np.asarray(portfolio.cash(group_by=None, in_sim_order=False))[-1]
        balances_at = monotonic()
    fingerprint = dict(
        orders=len(portfolio.order_records),
        ordersSha256=hashlib.sha256(portfolio.order_records.tobytes()).hexdigest(),
        equitySha256=hashlib.sha256(value.tobytes()).hexdigest(),
        finalAssetsSha256=hashlib.sha256(assets.tobytes()).hexdigest(),
        finalCashSha256=hashlib.sha256(cash.tobytes()).hexdigest(),
    )
    return fingerprint, dict(portfolio=portfolio_at-start, equity=value_at-portfolio_at,
                             balances=balances_at-value_at)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/history.bin'))
    parser.add_argument('--output', type=Path, default=Path('results/raw/vectorbt-ablation.json'))
    args = parser.parse_args()
    history = load_history(args.data)
    candles = np.ascontiguousarray(history[:, 1:5])
    signal = signals(np.rint(candles[:, 3] * 100).astype(np.int64), int(history[0, 0]), 1, 5, 6)
    ids = list(range(8))
    stops, takes = (np.array(values) for values in zip(*(parameters(i)[-2:] for i in ids)))
    utc = pd.to_datetime(history[:, 0].astype('int64') + 60, unit='s', utc=True)
    numeric = pd.RangeIndex(len(candles))
    cases = dict(legacy=(utc, legacy_orders, False, False),
                 numericIndex=(numeric, legacy_orders, False, False),
                 scalarOhlc=(numeric, orders, False, False),
                 boundedRecordsAndValidClose=(numeric, orders, True, False),
                 numericReducers=(numeric, orders, True, True))
    for callback, reducers in ((legacy_orders, False), (orders, False), (orders, True)):
        variant(candles[:16], numeric[:16], callback, signal[:16], stops, takes, False, reducers)
    reference = None
    timings = {name: [] for name in cases}
    for repeat in range(3):
        names = list(cases) if repeat % 2 == 0 else list(reversed(cases))
        for name in names:
            index, callback, bounded, reducers = cases[name]
            fingerprint, seconds = variant(candles, index, callback, signal, stops, takes, bounded, reducers)
            if reference is None:
                reference = fingerprint
            assert fingerprint == reference, name
            timings[name].append(seconds)
            gc.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(ids=ids, candles=len(candles), identical=reference, seconds=timings),
                                      indent=2) + '\n')


if __name__ == '__main__':
    main()
