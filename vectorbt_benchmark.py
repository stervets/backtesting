"""Native VectorBT flexible-order portfolios, independent columns per SMA pair."""
from time import monotonic

import numpy as np
import pandas as pd
import vectorbt as vbt
from numba import njit
from vectorbt.portfolio import dispatch, nb
from vectorbt.portfolio.enums import Direction, NoOrder
from vectorbt.records import dispatch as record_dispatch

from common import metrics, trace
from grid import CAPITAL, FEE


@njit(inline='always')
def trade_order(context, opening, high, low, close, event, stop, take):
    column = context.from_col
    position = context.last_position[column]
    if context.call_idx == 0 and position > 0:
        entry = context.order_records[context.last_oidx[column]]['price']
        stop_ticks = round(entry * 100) * (1000 - stop)
        take_ticks = round(entry * 100) * (1000 + take)
        op = round(opening * 100) * 1000
        if op <= stop_ticks or op >= take_ticks:
            price = opening
        elif round(low * 100) * 1000 <= stop_ticks:
            price = stop_ticks / 100000
        elif round(high * 100) * 1000 >= take_ticks:
            price = take_ticks / 100000
        elif event < 0:
            price = close
        else:
            return -1, NoOrder
        return column, nb.order_nb(size=-position, price=price, fees=FEE, direction=Direction.LongOnly)
    if context.call_idx < 2 and position == 0 and event > 0:
        return column, nb.order_nb(size=np.inf, price=close, fees=FEE, direction=Direction.LongOnly)
    return -1, NoOrder


@njit
def orders(context, candles, signals, stops, takes):
    column, minute = context.from_col, context.i
    return trade_order(context, candles[minute, 0], candles[minute, 1], candles[minute, 2],
                       candles[minute, 3], signals[minute], stops[column], takes[column])


@njit
def legacy_orders(context, candles, signals, stops, takes):
    column, minute = context.from_col, context.i
    opening, high, low, close = candles[minute]
    return trade_order(context, opening, high, low, close, signals[minute], stops[column], takes[column])


def numeric_value(pf, close):
    """Use the same ungrouped VectorBT reducers without holding cached frames."""
    records = pf.order_records
    engine = pf.engine
    col_map = record_dispatch.col_map(records['col'], close.shape[1], engine=engine)
    assets = dispatch.assets(dispatch.asset_flow(close.shape, records, col_map, Direction.Both, engine=engine),
                             engine=engine)
    cash = dispatch.cash(dispatch.cash_flow(close.shape, records, col_map, False, engine=engine),
                         np.full(close.shape[1], CAPITAL), engine=engine)
    value = dispatch.value(cash, dispatch.asset_value(close, assets, engine=engine), engine=engine)
    return value, assets[-1].copy(), cash[-1].copy()


class Benchmark:
    def __init__(self, history, legacy=False):
        self.legacy = legacy
        self.candles = np.ascontiguousarray(history[:, 1:5])
        self.timestamps = history[:, 0].astype('int64') + 60
        self.index = pd.to_datetime(self.timestamps, unit='s', utc=True) if legacy else pd.RangeIndex(len(history))

    def run(self, batch, signal, details=False):
        begin = monotonic()
        ids, parameters = zip(*batch)
        stops, takes = (np.array(values) for values in zip(*(params[-2:] for params in parameters)))
        candles = self.candles
        close_values = np.broadcast_to(candles[:, 3:4], (len(candles), len(ids)))
        close = pd.DataFrame(close_values, index=self.index, columns=list(ids))
        # Each crossover can open at most one position. Each entry has at most one sell.
        max_orders = max(1, 2 * np.count_nonzero(signal > 0) * len(ids))
        pf = vbt.Portfolio.from_order_func(
            close, legacy_orders if self.legacy else orders, candles, signal, stops, takes,
            flexible=True, init_cash=CAPITAL, freq='1min',
            max_orders=None if self.legacy else max_orders, fillna_close=self.legacy,
        )
        simulated = monotonic()
        if self.legacy:
            value = np.asarray(pf.value())
            asset = np.asarray(pf.assets(direction=Direction.Both))[-1]
            cash = np.asarray(pf.cash(group_by=None, in_sim_order=False))[-1]
        else:
            value, asset, cash = numeric_value(pf, close_values)
        orders_array = pf.order_records
        offsets = np.searchsorted(orders_array['col'], np.arange(len(ids) + 1))
        results = []
        for col, config_id in enumerate(ids):
            fills = orders_array[offsets[col]:offsets[col + 1]]
            buys, sells = fills[fills['side'] == 0], fills[fills['side'] == 1]
            count = len(sells)
            pnl = (sells['size'] * sells['price'] - sells['fees']
                   - buys['size'][:count] * buys['price'][:count] - buys['fees'][:count])
            equity = value[:, col]
            summary = metrics(equity, cash[col], asset[col], count, fills['fees'].sum(), len(fills), pnl)
            row = dict(id=config_id, metrics=summary)
            if details:
                entries, exits = ([tuple(fill[field] for field in ('idx', 'price', 'size', 'fees'))
                                  for fill in side] for side in (buys, sells))
                row.update(fills=trace(candles, self.timestamps, entries, exits, stops[col], takes[col]),
                           equity=equity.copy())
            results.append(row)
        return results, simulated - begin, monotonic() - simulated

    def warm_jit(self, history, batch_size):
        # Same dtype/layout as the timed batches, but only 16 rows. Compilation is timed.
        warmup = Benchmark(history[:16], legacy=self.legacy)
        signal = np.zeros(16, dtype=np.int8)
        signal[1] = 1
        signal[4] = -1
        warmup.run([(i, (1, 5, 6, 5, 10)) for i in range(batch_size)], signal)
