"""Canonical random access without materializing the parameter grid."""
import json
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

GRID = json.loads(Path(__file__).with_name('grid.json').read_text())
METRICS = GRID['metrics']
CAPITAL, FEE = GRID['capital'], GRID['fee']
FAST = range(GRID['fast'][0], GRID['fast'][1] + 1)
STOP_MIN, STOP_MAX = GRID['stopPermille']
TAKE_MIN, TAKE_MAX = GRID['takePermille']
TAKES = TAKE_MAX - TAKE_MIN + 1
PROTECTIONS = (STOP_MAX - STOP_MIN + 1) * TAKES
PAIR_OFFSETS = tuple(accumulate((GRID['slow'][1] - fast for fast in FAST), initial=0))
PER_TF = PAIR_OFFSETS[-1] * PROTECTIONS


def parameters(config_id):
    if not 0 <= config_id < GRID['count']:
        raise ValueError(f'Invalid configuration ID: {config_id}')
    tf_idx, within_tf = divmod(config_id, PER_TF)
    pair, protection = divmod(within_tf, PROTECTIONS)
    fast_idx = bisect_right(PAIR_OFFSETS, pair) - 1
    fast = FAST[fast_idx]
    stop, take = divmod(protection, TAKES)
    return (GRID['timeframes'][tf_idx], fast, fast + 1 + pair - PAIR_OFFSETS[fast_idx],
            STOP_MIN + stop, TAKE_MIN + take)
