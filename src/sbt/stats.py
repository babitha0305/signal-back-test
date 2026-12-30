"""Performance statistics and block-bootstrap inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 252


def sharpe(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=1)
    return float(np.sqrt(PERIODS) * r.mean() / sd) if sd > 0 else 0.0


def ann_return(r) -> float:
    return float(np.mean(np.asarray(r, dtype=float)) * PERIODS)


def ann_vol(r) -> float:
    return float(np.std(np.asarray(r, dtype=float), ddof=1) * np.sqrt(PERIODS))


def max_drawdown(r: pd.Series) -> float:
    equity = (1.0 + r.fillna(0.0)).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def _block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:n]


def bootstrap_sharpe_ci(r, block: int = 21, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Moving-block bootstrap confidence interval for the annualised Sharpe ratio."""
    x = np.asarray(r, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    stats = np.array([sharpe(x[_block_indices(len(x), block, rng)]) for _ in range(n_boot)])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def bootstrap_sharpe_diff_p(a, b, block: int = 21, n_boot: int = 2000, seed: int = 0) -> float:
    """Two-sided p-value for Sharpe(a) - Sharpe(b) = 0, resampling dates jointly."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    observed = sharpe(a) - sharpe(b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = _block_indices(len(a), block, rng)
        diffs[i] = sharpe(a[idx]) - sharpe(b[idx])
    centred = diffs - diffs.mean()
    return float((np.abs(centred) >= abs(observed)).mean())


def summary(r: pd.Series) -> dict:
    return {
        "ann_return": ann_return(r),
        "ann_vol": ann_vol(r),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "days": int(r.notna().sum()),
    }
