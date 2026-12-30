"""Pre-declared extra analyses. Each one is declared in the README first and scores the test period once.

An analysis refuses to run if it is not declared or if its label is already in results/eval_log.json.
The log entry is written before anything is scored, so a run that crashes still counts as a look.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .backtest import buy_and_hold_equal_weight, run_backtest
from .data import clean_prices, load_prices
from .run import GRID, choose_on_train, weights_for
from .stats import bootstrap_sharpe_ci, bootstrap_sharpe_diff_p, sharpe, summary

SPLIT = "2018-01-01"
TRAIN_END = "2017-12-31"
END = "2026-12-30"  # last day of the frozen run
COST_BPS = 5.0
COST_LEVELS = [0, 5, 10, 20]
MARKET = "SPY"
ALPHA_FROZEN = 0.05 / 3  # same interval as the frozen run
N_INTERVALS = 21  # 3 frozen + 3 (A) + 12 (B) + 3 (C)
ALPHA_ALL = 0.05 / N_INTERVALS
N_BOOT_ALL = 20000  # the stricter interval sits further out in the tails
STOCKS = [
    "MSFT", "INTC", "JPM", "BAC", "JNJ", "PFE", "XOM", "CVX", "PG", "KO",
    "HD", "MCD", "GE", "CAT", "VZ", "T", "DUK", "SO", "NEM", "FCX",
]
HEADING = "## Pre-declared extra analyses"


def declaration(readme: str) -> str:
    """The README section that declares the extra analyses."""
    if HEADING not in readme:
        raise SystemExit(f"README has no '{HEADING}' section; declare the analysis before running it")
    return readme.split(HEADING, 1)[1].split("\n## ", 1)[0].strip()


def frozen_params(out: Path) -> dict:
    rows = json.loads((out / "test_results.json").read_text())
    return {name: rows[name]["params"] for name in GRID}


def score(r: pd.Series, bench: pd.Series) -> dict:
    strict = bootstrap_sharpe_ci(r, alpha=ALPHA_ALL, n_boot=N_BOOT_ALL)
    return {
        **summary(r),
        "sharpe_ci_bonferroni": list(bootstrap_sharpe_ci(r, alpha=ALPHA_FROZEN)),
        "sharpe_ci_all_looks": list(strict),
        "p_vs_equal_weight": bootstrap_sharpe_diff_p(r, bench.reindex(r.index)),
        "passes": strict[0] > 0,
    }


def test_window(r: pd.Series) -> pd.Series:
    return r.loc[SPLIT:END].dropna()


test_window.__test__ = False  # not a pytest test


def beta_hedged_benchmark(prices, out):
    ew, market = buy_and_hold_equal_weight(prices), prices[MARKET].pct_change()
    train = pd.concat([ew, market], axis=1).loc[:TRAIN_END].dropna()
    beta = float(train.iloc[:, 0].cov(train.iloc[:, 1]) / train.iloc[:, 1].var())
    r = test_window(ew - beta * market)
    m = market.reindex(r.index)
    frozen = json.loads((out / "test_results.json").read_text())
    return {
        "beta_hedged_equal_weight": {
            "train_beta": beta,
            **summary(r),
            "sharpe_ci_bonferroni": list(bootstrap_sharpe_ci(r, alpha=ALPHA_FROZEN)),
            "leftover_test_beta": float(r.cov(m) / m.var()),
        },
        "signals_vs_zero": {
            name: {
                "sharpe": frozen[name]["sharpe"],
                "sharpe_ci_bonferroni": frozen[name]["sharpe_ci_bonferroni"],
                "interval_excludes_zero": not (
                    frozen[name]["sharpe_ci_bonferroni"][0] <= 0 <= frozen[name]["sharpe_ci_bonferroni"][1]
                ),
            }
            for name in GRID
        },
        "alpha_bonferroni": ALPHA_FROZEN,
    }


def refit_weights(prices, cost_bps=COST_BPS):
    """Weights whose parameters are re-chosen each January on all earlier data, and the choices made."""
    years = range(pd.Timestamp(SPLIT).year, pd.Timestamp(END).year + 1)
    picks = {y: choose_on_train(prices, pd.Timestamp(y - 1, 12, 31), cost_bps) for y in years}
    # Row t is traded on day t+1, so it belongs to the year of the next trading day.
    index = prices.index
    trade_year = pd.Series(index.year, index=index).shift(-1).fillna(index[-1].year)
    weights = {}
    for name in GRID:
        w = weights_for(prices, name, picks[years[0]][name]["params"])
        for y in years[1:]:
            rows = trade_year == y
            w.loc[rows] = weights_for(prices, name, picks[y][name]["params"]).loc[rows]
        weights[name] = w
    return weights, picks


def rolling_refit_a(prices, out):
    weights, picks = refit_weights(prices)
    bench = buy_and_hold_equal_weight(prices)
    return {
        name: {
            "params_by_year": {str(y): picks[y][name]["params"] for y in picks},
            **score(test_window(run_backtest(prices, w, COST_BPS)), bench),
        }
        for name, w in weights.items()
    }


def cost_sensitivity_b(prices, out):
    bench = buy_and_hold_equal_weight(prices)
    rows, daily = {}, {}
    for name, params in frozen_params(out).items():
        w = weights_for(prices, name, params)
        rows[name] = {}
        for bps in COST_LEVELS:
            r = test_window(run_backtest(prices, w, float(bps)))
            rows[name][str(bps)] = score(r, bench)
            if bps == COST_BPS:
                daily[name] = r
    daily["equal_weight_benchmark"] = test_window(bench)
    pd.DataFrame(daily).to_csv(out / "daily_returns_5bps.csv", index_label="Date")
    return rows


def second_universe_c(prices, out):
    bench = buy_and_hold_equal_weight(prices)
    rows = {}
    for name, params in frozen_params(out).items():
        full = run_backtest(prices, weights_for(prices, name, params), COST_BPS)
        rows[name] = {
            "params": params,
            "train_sharpe": sharpe(full.loc[:TRAIN_END].dropna()),
            **score(test_window(full), bench),
        }
    rows["equal_weight_stocks"] = summary(test_window(bench))
    return rows


def etfs():
    return load_prices()


def stocks():
    return load_prices(STOCKS, end="2026-12-31", cache="data/prices_stocks.csv")


ANALYSES = {  # label: (data, analysis)
    "beta_hedged_benchmark": (etfs, beta_hedged_benchmark),
    "rolling_refit_A": (etfs, rolling_refit_a),
    "cost_sensitivity_B": (etfs, cost_sensitivity_b),
    "second_universe_C": (stocks, second_universe_c),
}


def run_once(label: str, prices: pd.DataFrame, out="results", readme="README.md") -> dict:
    out, analysis = Path(out), ANALYSES[label][1]
    text = declaration(Path(readme).read_text(encoding="utf-8"))
    if label not in text:
        raise SystemExit(f"{label} is not declared in the README")
    log = out / "eval_log.json"
    history = json.loads(log.read_text())
    target = out / f"{label}.json"
    if target.exists() or any(entry.get("label") == label for entry in history):
        raise SystemExit(f"{label} has already been run; it is scored once only")
    history.append({
        "when": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "split": SPLIT,
        "cost_bps": COST_LEVELS if label == "cost_sensitivity_B" else COST_BPS,
        "declaration_sha256": hashlib.sha256(text.encode()).hexdigest(),
    })
    log.write_text(json.dumps(history, indent=2))
    result = {
        "label": label,
        "test_start": SPLIT,
        "test_end": END,
        "n_intervals": N_INTERVALS,
        "results": analysis(clean_prices(prices), out),
    }
    target.write_text(json.dumps(result, indent=2))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label", choices=ANALYSES)
    label = ap.parse_args(argv).label
    print(json.dumps(run_once(label, ANALYSES[label][0]()), indent=2))


if __name__ == "__main__":
    main()
