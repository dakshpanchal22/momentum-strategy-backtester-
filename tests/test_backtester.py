import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
from backtester import *


def test_max_drawdown():
    eq = pd.Series([1, 2, 1, 3])
    assert abs(max_drawdown(eq) + 0.5) < 1e-9


def test_no_lookahead_and_costs():
    prices = pd.Series([100, 110, 121, 121.0])
    sig = pd.Series([1, 1, 0, 0.0])
    res = backtest(prices, sig, cost_bps=0)
    # Position is delayed by a day: day 0 flat, days 1-2 long.
    assert list(res["position"]) == [0, 1, 1, 0]
    res_c = backtest(prices, sig, cost_bps=100)
    assert res_c["strategy_ret"].sum() < res["strategy_ret"].sum()


def test_runs_on_synthetic():
    table, _ = report(synthetic_prices())
    assert {"Sharpe", "MaxDrawdown"} <= set(table.columns)
