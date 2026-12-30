"""Frozen-protocol experiment: choose parameters on the train period, score once on the test period.

Every call that scores the test period is appended to results/eval_log.json so the number of
looks at the test data is on the record.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import signals as S
from .backtest import buy_and_hold_equal_weight, run_backtest
from .data import DEFAULT_TICKERS, clean_prices, load_prices
from .stats import bootstrap_sharpe_ci, bootstrap_sharpe_diff_p, sharpe, summary

GRID = {
    "momentum": [{"lookback": 126}, {"lookback": 252}],
    "reversal": [{"lookback": 3}, {"lookback": 5}, {"lookback": 10}],
    "trend": [{"window": 100}, {"window": 200}],
}
REBAL = {"momentum": 21, "reversal": 5, "trend": 21}


def weights_for(prices, name, params):
    return S.to_weights(S.SIGNALS[name](prices, **params), REBAL[name])


def choose_on_train(prices, train_end, cost_bps):
    chosen = {}
    for name, grid in GRID.items():
        best = None
        for params in grid:
            r = run_backtest(prices, weights_for(prices, name, params), cost_bps).loc[:train_end]
            s = sharpe(r.dropna())
            if best is None or s > best[0]:
                best = (s, params)
        chosen[name] = {"params": best[1], "train_sharpe": best[0]}
    return chosen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--split", default="2018-01-01", help="train ends before this date; test starts here")
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--cache", default="data/prices.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    if (Path(a.out) / "test_results.json").exists():
        ap.error(f"{a.out}/test_results.json already exists and is never overwritten; use --out for a separate copy")

    prices = clean_prices(load_prices(DEFAULT_TICKERS, a.start, cache=a.cache))
    train_end = pd.Timestamp(a.split) - pd.offsets.Day(1)
    chosen = choose_on_train(prices, train_end, a.cost_bps)

    bench = buy_and_hold_equal_weight(prices).loc[a.split:]
    n_tests = len(GRID)
    alpha = 0.05 / n_tests  # Bonferroni across the signals tried
    rows = {}
    for name, c in chosen.items():
        r = run_backtest(prices, weights_for(prices, name, c["params"]), a.cost_bps).loc[a.split:].dropna()
        lo, hi = bootstrap_sharpe_ci(r, alpha=alpha)
        rows[name] = {
            **c,
            **summary(r),
            "sharpe_ci_bonferroni": [lo, hi],
            "p_vs_equal_weight": bootstrap_sharpe_diff_p(r, bench.reindex(r.index)),
        }
    rows["equal_weight_benchmark"] = summary(bench.dropna())

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_results.json").write_text(json.dumps(rows, indent=2))
    log = out / "eval_log.json"
    history = json.loads(log.read_text()) if log.exists() else []
    history.append({"when": datetime.now(timezone.utc).isoformat(), "split": a.split, "cost_bps": a.cost_bps})
    log.write_text(json.dumps(history, indent=2))
    print(json.dumps(rows, indent=2))
    print(f"\nTest-period evaluations logged so far: {len(history)}")


if __name__ == "__main__":
    main()
