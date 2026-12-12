"""Three minute phases, with native FractionalBacktest orders and accounting."""
from time import monotonic

import numpy as np
import pandas as pd
import backtesting.backtesting as engine
from backtesting import Strategy
from backtesting.lib import FractionalBacktest

from common import metrics, trace
from grid import CAPITAL, FEE

UNIT = 1e-18
ALL_IN = 1 - 4 * np.finfo(float).eps

# Disable the progress meter for millions of calls to Backtest.run().
engine._tqdm = lambda iterable, **kwargs: iterable


class CloseStrategy(Strategy):
    signal = None
    stop = 0
    take = 0
    legacy = False

    def init(self):
        pass

    def next(self):
        row = len(self.data) - 1
        if row % 3 != 1:
            return
        event = self.signal[row // 3]
        if event > 0 and not self.position:
            close = self.data.Close[-1]
            if self.legacy:
                stop = close * (1000 - self.stop) / 1000
                take = close * (1000 + self.take) / 1000
            else:
                cents = round(close / UNIT * 100)
                stop = (cents * (1000 - self.stop) / 100000) * UNIT
                take = (cents * (1000 + self.take) / 100000) * UNIT
            self.buy(size=ALL_IN, sl=stop, tp=take)
        elif event < 0 and self.position:
            self.sell(size=abs(self.position.size))


class Benchmark:
    def __init__(self, history, legacy=False):
        self.legacy = legacy
        self.candles = history[:, 1:5]
        self.timestamps = history[:, 0].astype('int64') + 60
        phases = np.repeat(self.candles, 3, axis=0)
        phases[0::3] = self.candles[:, :1]
        phases[2::3] = self.candles[:, 3:4]
        stamps = (self.timestamps[:, None] + [-2, -1, 0]).ravel()
        frame = pd.DataFrame(phases, columns=['Open', 'High', 'Low', 'Close'],
                             index=pd.to_datetime(stamps, unit='s', utc=True))
        frame['Volume'] = np.repeat(history[:, 5], 3)
        self.backtest = FractionalBacktest(
            frame, CloseStrategy, fractional_unit=UNIT, cash=CAPITAL,
            commission=FEE, trade_on_close=True, finalize_trades=False,
        )

    def run(self, batch, signal, details=False):
        ((config_id, params),) = batch
        stop, take = params[-2:]
        begin = monotonic()
        result = self.backtest.run(signal=signal, stop=stop, take=take, legacy=self.legacy)
        simulated = monotonic()
        fills = result['_trades']
        live = result['_strategy'].trades
        assert len(live) <= 1
        equity = result['_equity_curve']['Equity'].to_numpy()[2::3]
        asset = live[0].size * UNIT if live else 0.0
        fees = fills['Commission'].sum() + sum(trade.size * trade.entry_price * FEE for trade in live)
        cash = equity[-1] - asset * self.candles[-1, 3]
        summary = metrics(equity, cash, asset, len(fills), fees, 2 * len(fills) + len(live),
                          fills['PnL'].to_numpy())
        row = dict(id=config_id, metrics=summary)
        if details:
            entries, exits = [], []
            for fill in fills.itertuples():
                entries.append((fill.EntryBar // 3, fill.EntryPrice, fill.Size, fill.Size * fill.EntryPrice * FEE))
                exits.append((fill.ExitBar // 3, fill.ExitPrice, fill.Size, fill.Size * fill.ExitPrice * FEE))
            for trade in live:
                entries.append((trade.entry_bar // 3, trade.entry_price / UNIT, trade.size * UNIT,
                                trade.size * trade.entry_price * FEE))
            row.update(fills=trace(self.candles, self.timestamps, entries, exits, stop, take), equity=equity)
        return [row], simulated - begin, monotonic() - simulated
