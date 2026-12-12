import numpy as np

from grid import CAPITAL, METRICS


def load_history(path):
    return np.fromfile(path, dtype='<f8').reshape(-1, 7)


def signals(close_cents, first_open, tf, fast, slow):
    result = np.zeros(len(close_cents), dtype=np.int8)
    offset = (-(first_open // 60)) % tf + tf - 1
    totals = np.concatenate(([0], np.cumsum(close_cents[offset::tf], dtype=np.int64)))
    if len(totals) <= slow + 1:
        return result
    fast_sum = totals[slow:] - totals[slow-fast:-fast]
    slow_sum = totals[slow:] - totals[:-slow]
    diff = fast_sum * slow - slow_sum * fast
    result[offset + slow * tf::tf] = ((diff[:-1] <= 0) & (diff[1:] > 0)).astype(np.int8) - (
        (diff[:-1] >= 0) & (diff[1:] < 0)).astype(np.int8)
    return result


def metrics(equity, cash, asset, closed, fees, executions, pnl):
    final = float(equity[-1])
    peak = np.maximum(np.maximum.accumulate(equity), CAPITAL)
    drawdown = np.max((peak - equity) / peak)
    loss = -pnl[pnl < 0].sum()
    profit = pnl[pnl > 0].sum()
    factor = float(profit / loss) if loss else 'Infinity' if profit else 0.0
    return dict(zip(METRICS, (final / CAPITAL - 1, float(drawdown), int(closed), float(fees),
                              factor, int(executions), final, float(cash), float(asset))))


def trace(candles, timestamps, entries, exits, stop, take):
    fills = []
    for position, (minute, price, size, fee) in enumerate(entries):
        fills.append(dict(t=int(timestamps[minute]), side='buy', reason='market',
                          price=float(price), quantity=float(size), fee=float(fee)))
        if position >= len(exits):
            continue
        minute, fill, size, fee, *market = exits[position]
        op, hi, lo = (round(value * 100) * 1000 for value in candles[minute, :3])
        stop_ticks = round(price * 100) * (1000 - stop)
        take_ticks = round(price * 100) * (1000 + take)
        if market and market[0]:
            reason = 'market'
        elif op <= stop_ticks:
            reason = 'stopLoss'
        elif op >= take_ticks:
            reason = 'takeProfit'
        elif lo <= stop_ticks:
            reason = 'stopLoss'
        elif hi >= take_ticks:
            reason = 'takeProfit'
        else:
            reason = 'market'
        fills.append(dict(t=int(timestamps[minute]), side='sell', reason=reason,
                          price=float(fill), quantity=float(size), fee=float(fee)))
    return fills
