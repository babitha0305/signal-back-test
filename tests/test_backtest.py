import numpy as np
import pandas as pd

from sbt import signals as S
from sbt.backtest import run_backtest
from sbt.stats import bootstrap_sharpe_ci, bootstrap_sharpe_diff_p, sharpe


def panel(n=3000, k=8, seed=0, drift=None, vol=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    mu = np.zeros(k) if drift is None else np.asarray(drift)
    rets = rng.normal(mu, vol, size=(n, k))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"A{i}" for i in range(k)])


def weights(prices, name="momentum"):
    params = {"momentum": {"lookback": 126}, "reversal": {"lookback": 5}, "trend": {"window": 100}}[name]
    return S.to_weights(S.SIGNALS[name](prices, **params), 21)


def test_weights_are_dollar_neutral_with_unit_gross():
    w = weights(panel()).iloc[300:]
    assert np.allclose(w.sum(axis=1), 0.0, atol=1e-9)
    assert np.allclose(w.abs().sum(axis=1), 1.0, atol=1e-9)


def test_no_lookahead_changing_the_future_does_not_change_the_past():
    p = panel(n=1500, seed=1)
    cut = 1000
    base = run_backtest(p, weights(p), 5.0)
    p2 = p.copy()
    p2.iloc[cut:] = p2.iloc[cut:] * np.random.default_rng(9).uniform(0.5, 2.0, size=p2.iloc[cut:].shape)
    changed = run_backtest(p2, weights(p2), 5.0)
    assert np.allclose(base.iloc[:cut].fillna(0), changed.iloc[:cut].fillna(0))


def test_costs_reduce_returns_by_turnover_times_bps():
    p = panel(n=800, seed=2)
    w = weights(p)
    free = run_backtest(p, w, 0.0)
    paid = run_backtest(p, w, 10.0)
    turnover = w.shift(1).fillna(0).diff().abs().sum(axis=1).fillna(0)
    assert np.allclose((free - paid).fillna(0), turnover * 10.0 / 1e4)
    assert (free - paid).fillna(0).min() >= 0


def test_random_walks_give_no_significant_sharpe():
    p = panel(n=4000, seed=3)
    for name in ("momentum", "reversal", "trend"):
        r = run_backtest(p, weights(p, name), 5.0).dropna()
        lo, hi = bootstrap_sharpe_ci(r, n_boot=500, seed=1)
        assert lo < 0.0 < hi, (name, lo, hi)


def test_planted_trend_is_found_by_momentum():
    rng = np.random.default_rng(4)
    n, k = 4000, 8
    # each asset's drift flips sign rarely, so past winners keep winning
    regime = np.repeat(rng.choice([-1, 1], size=(n // 250 + 1, k)), 250, axis=0)[:n]
    rets = rng.normal(0.0008 * regime, 0.01)
    idx = pd.bdate_range("2005-01-03", periods=n)
    p = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"A{i}" for i in range(k)])
    r = run_backtest(p, weights(p, "momentum"), 5.0).dropna()
    assert sharpe(r) > 0.5


def test_sharpe_diff_p_is_large_for_identical_series():
    r = np.random.default_rng(5).normal(0.0003, 0.01, 2000)
    assert bootstrap_sharpe_diff_p(r, r.copy(), n_boot=300) >= 0.9
