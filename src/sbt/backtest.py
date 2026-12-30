"""Backtest with a one-day execution lag and proportional trading costs."""
from __future__ import annotations

import pandas as pd


def run_backtest(prices: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 5.0) -> pd.Series:
    """Daily portfolio returns.

    Weights computed from data up to the close of day t are applied to the return of day t+1
    (shift by one), so no signal ever trades on information it could not have had.
    Cost is cost_bps per unit of one-way turnover.
    """
    rets = prices.pct_change()
    w = weights.reindex(rets.index).shift(1).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)
    return gross - turnover * cost_bps / 1e4


def buy_and_hold_equal_weight(prices: pd.DataFrame) -> pd.Series:
    """Benchmark: equal weight, rebalanced daily, no costs counted."""
    return prices.pct_change().mean(axis=1)
