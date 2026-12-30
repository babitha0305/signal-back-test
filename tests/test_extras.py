import json

import numpy as np
import pandas as pd
import pytest

from sbt import extras as X
from sbt import run
from sbt.backtest import run_backtest
from sbt.data import DEFAULT_TICKERS
from sbt.run import weights_for

PARAMS = {"momentum": {"lookback": 126}, "reversal": {"lookback": 10}, "trend": {"window": 100}}


@pytest.fixture(scope="module")
def prices():
    idx = pd.bdate_range("2012-01-02", X.END)
    rng = np.random.default_rng(0)
    rets = 0.7 * rng.normal(0.0003, 0.01, (len(idx), 1)) + rng.normal(0, 0.006, (len(idx), len(DEFAULT_TICKERS)))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=DEFAULT_TICKERS)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "N_BOOT_ALL", 50)
    rows = {k: {"params": p, "sharpe": 0.1, "sharpe_ci_bonferroni": [-0.5, 0.7]} for k, p in PARAMS.items()}
    (tmp_path / "test_results.json").write_text(json.dumps(rows))
    (tmp_path / "eval_log.json").write_text(json.dumps([{"when": "first"}]))
    readme = tmp_path / "README.md"
    readme.write_text(f"{X.HEADING}\n" + "\n".join(X.ANALYSES) + "\n## Results\n")
    return {"out": tmp_path, "readme": readme}


@pytest.mark.parametrize("label", list(X.ANALYSES))
def test_each_analysis_runs_once_and_is_logged(prices, project, label):
    before = (project["out"] / "test_results.json").read_bytes()
    result = X.run_once(label, prices, **project)
    assert json.loads((project["out"] / f"{label}.json").read_text()) == result
    log = json.loads((project["out"] / "eval_log.json").read_text())
    assert log[0] == {"when": "first"} and [e.get("label") for e in log[1:]] == [label]
    with pytest.raises(SystemExit, match="already been run"):
        X.run_once(label, prices, **project)
    assert len(json.loads((project["out"] / "eval_log.json").read_text())) == 2
    assert (project["out"] / "test_results.json").read_bytes() == before


def test_undeclared_analysis_is_refused_and_not_logged(prices, project):
    project["readme"].write_text(f"{X.HEADING}\nnothing here\n## Results\nrolling_refit_A\n")
    with pytest.raises(SystemExit, match="not declared"):
        X.run_once("rolling_refit_A", prices, **project)
    assert len(json.loads((project["out"] / "eval_log.json").read_text())) == 1


def test_refit_uses_only_earlier_data(prices):
    base, picks = X.refit_weights(prices)
    changed = prices.copy()
    future = changed.index >= "2022-01-01"
    noise = np.random.default_rng(1).uniform(0.5, 2.0, changed[future].shape)
    changed.loc[future] = changed.loc[future] * noise
    other, other_picks = X.refit_weights(changed)
    for name in base:
        assert all(picks[y][name] == other_picks[y][name] for y in range(2018, 2023))
        a, b = run_backtest(prices, base[name]), run_backtest(changed, other[name])
        assert np.allclose(a[:"2021-12-31"].fillna(0), b[:"2021-12-31"].fillna(0))


def test_refit_trades_each_years_own_choice(prices, monkeypatch):
    options = X.GRID["reversal"]

    def alternate(p, train_end, cost):
        return {**{k: {"params": v} for k, v in PARAMS.items()}, "reversal": {"params": options[train_end.year % 3]}}

    monkeypatch.setattr(X, "choose_on_train", alternate)
    r = run_backtest(prices, X.refit_weights(prices)[0]["reversal"], 0.0)
    for y in range(2018, 2027):
        expected = run_backtest(prices, weights_for(prices, "reversal", options[(y - 1) % 3]), 0.0)
        assert np.allclose(r[str(y)], expected[str(y)])


def test_higher_costs_lower_returns(prices, project):
    rows = X.run_once("cost_sensitivity_B", prices, **project)["results"]
    for by_cost in rows.values():
        returns = [by_cost[str(c)]["ann_return"] for c in X.COST_LEVELS]
        assert returns == sorted(returns, reverse=True)


def test_hedge_removes_market_beta(prices, project):
    row = X.run_once("beta_hedged_benchmark", prices, **project)["results"]["beta_hedged_equal_weight"]
    assert row["train_beta"] > 0.3
    assert abs(row["leftover_test_beta"]) < 0.1


def test_frozen_run_refuses_to_overwrite(project):
    with pytest.raises(SystemExit):
        run.main(["--out", str(project["out"])])
    assert len(json.loads((project["out"] / "eval_log.json").read_text())) == 1
