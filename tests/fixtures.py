from pathlib import Path

import numpy as np

from download_data import START

REFERENCE = Path(__file__).with_name('reference')


def history(ohlc):
    stamps = START + 60 * np.arange(len(ohlc))
    return np.column_stack((stamps, ohlc, np.ones(len(ohlc)), np.asarray(ohlc)[:, 3]))


def prior_fixture():
    closes = [100, 100, 100, 100, 100, 99, 101, 101, 100, 99, 99, 100]
    rows = []
    for minute, close in enumerate(closes):
        opening = closes[minute - 1] if minute else close
        high, low = (103, 99) if minute in (7, 8) else (max(opening, close), min(opening, close))
        rows.append((opening, high, low, close))
    return history(rows)


def protection_cases():
    flat = (100, 100, 100, 100)
    yield ('gap_down_and_reentry', history([flat, (100, 103, 97, 100), (98, 104, 97, 101), flat]),
           [0, 1, 1, 0], [(1, 'buy', 'market', 100), (2, 'sell', 'stopLoss', 98), (2, 'buy', 'market', 101),
                          (3, 'sell', 'stopLoss', 100)])
    yield ('gap_up_before_intrabar_sl', history([flat, flat, (102, 105, 90, 100)]), [0, 1, -1],
           [(1, 'buy', 'market', 100), (2, 'sell', 'takeProfit', 102)])
    yield ('sl_before_tp', history([flat, (100, 104, 95, 100), (100, 104, 95, 100)]), [0, 1, -1],
           [(1, 'buy', 'market', 100), (2, 'sell', 'stopLoss', 99.5)])
    yield ('take_at_exact_cent', history([(91, 91, 91, 91), (91, 91, 91, 91), (91, 91.91, 91, 91)]), [0, 1, 0],
           [(1, 'buy', 'market', 91), (2, 'sell', 'takeProfit', 91.91)])
    yield ('close_then_sell_on_final_close', history([flat, flat, (100, 100.7, 100, 100.5)]), [0, 1, -1],
           [(1, 'buy', 'market', 100), (2, 'sell', 'market', 100.5)])
    yield ('entry_on_final_close', history([flat, flat, (100, 104, 95, 100)]), [0, 0, 1],
           [(2, 'buy', 'market', 100)])
