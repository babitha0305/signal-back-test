"""Cross-sectional signals. A signal at row t uses prices up to and including t only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Return from t-lookback to t-skip (skips the most recent month)."""
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def reversal(prices: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Negative of the recent return: recent losers are bought."""
    return -(prices / prices.shift(lookback) - 1.0)


def trend(prices: pd.DataFrame, window: int = 200) -> pd.DataFrame:
    """Distance of price from its moving average."""
    return prices / prices.rolling(window).mean() - 1.0


SIGNALS = {"momentum": momentum, "reversal": reversal, "trend": trend}


def to_weights(score: pd.DataFrame, rebalance_every: int = 21) -> pd.DataFrame:
    """Dollar-neutral rank weights with gross exposure 1, held between rebalances."""
    ranks = score.rank(axis=1)
    centred = ranks.sub(ranks.mean(axis=1), axis=0)
    gross = centred.abs().sum(axis=1).replace(0.0, np.nan)
    w = centred.div(gross, axis=0)
    mask = np.zeros(len(w), dtype=bool)
    mask[::rebalance_every] = True
    w = w.where(pd.Series(mask, index=w.index), np.nan).ffill()
    return w.fillna(0.0)
