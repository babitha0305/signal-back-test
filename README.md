# signal-backtest

Frozen train/test backtest of three simple cross-sectional signals (momentum, short-term reversal, trend) on
liquid ETFs, with a one-day execution lag, trading costs and bootstrap inference. It is built to answer one
question honestly: **does any of these signals beat an equal-weight benchmark after costs, out of sample?**
The answer here is no: see [Results](#results).

## Protocol (fixed before looking at test results)

This is a single frozen train/test split. The only rolling analysis is the separately declared `rolling_refit_A`.

1. **Data:** daily adjusted closes for 11 ETFs from Yahoo Finance (`yfinance`), 2005 onward. The tickers are in `src/sbt/data.py`.
2. **Train / test split:** parameters are chosen on data before `2018-01-01` only (a small grid per signal, by train Sharpe) and then frozen.
3. **Test:** each frozen signal is scored on 2018 onward. Every scoring run is appended to `results/eval_log.json`, so the number of looks at the test data is on the record.
4. **Execution:** weights computed from data up to the close of day *t* are applied to day *t+1* returns. `tests/test_backtest.py` checks that changing future prices cannot change past returns.
5. **Costs:** 5 bps per unit of one-way turnover (change with `--cost-bps`).
6. **Inference:** moving-block bootstrap (21-day blocks) for the Sharpe ratio, with a Bonferroni-adjusted interval (alpha = 0.05 / 3 signals), and a paired bootstrap test against the equal-weight benchmark.

## Pre-declared extra analyses

Written before any of these analyses was run and before any stock data was downloaded, but after the frozen
result above was known. Nothing in this section is edited after the runs. Each analysis runs once with
`python -m sbt.extras <label>`, which adds its label and a SHA-256 of this section to `results/eval_log.json`
before scoring. Every result is reported, good or bad. If a run fails, that is reported too.

**Common rules.** Same signals, parameter grid, rebalancing, one-day lag and split date as the frozen run. Test
period 2018-01-01 to 2026-12-30. Cost is 5 bps unless stated. Each signal gets two Sharpe intervals: the
frozen run's interval (alpha = 0.05 / 3, 2,000 resamples) for comparison, and a stricter one that adjusts for all
21 signal intervals in this repo (3 frozen + 3 in A + 12 in B + 3 in C; alpha = 0.05 / 21, 20,000 resamples).

**Pass or fail.** A signal passes only if the lower end of its stricter interval is above zero. Anything else
is a fail. A pass in an extra analysis does not overturn the frozen result, which stays the main one.

### `beta_hedged_benchmark`: a market-hedged benchmark

- **What:** the equal-weight ETF return minus beta times the SPY return. Beta is estimated once on data before
  2018 and then held fixed. No costs or financing are charged.
- **Why:** the signals are dollar-neutral, so a long-only benchmark is not a like-for-like comparison.
- **Pass or fail:** none, because this is a reference row and not a signal. The main test is each frozen signal's
  existing Sharpe interval against zero. No signal is re-scored here.

### `rolling_refit_A`: rolling re-fit (a true walk-forward)

- **What:** each January from 2018 to 2026, choose each signal's parameters again by Sharpe ratio on all data up to
  the previous 31 December (an expanding window), then trade that calendar year. Turnover from switching
  parameters is charged.
- **Why:** to see whether the frozen result depends on parameters going stale.
- **Pass or fail:** as above, for each signal.

### `cost_sensitivity_B`: trading costs

- **What:** the frozen signals and parameters at 0, 5, 10 and 20 bps. The 5 bps row should reproduce the frozen
  result exactly, which checks the code. Its daily returns are saved for the equity plot.
- **Why:** to see whether costs explain the result.
- **Pass or fail:** as above, for each signal and cost level. A pass at 0 bps only would not count as tradable.

### `second_universe_C`: a second universe

- **What:** the frozen parameters, with no re-fitting, on 20 US stocks: MSFT, INTC, JPM, BAC, JNJ, PFE, XOM, CVX,
  PG, KO, HD, MCD, GE, CAT, VZ, T, DUK, SO, NEM, FCX. The benchmark is their equal-weight average.
- **How they were chosen:** two large companies from each of ten sectors, all listed before 2005 and still trading
  under the same ticker. If any ticker fails the data checks, the analysis does not run and no stock is swapped in.
- **Why:** to see whether the result is specific to these ETFs. The assets are new, but the dates are the same.
- **Survivorship bias warning:** the stocks were picked today, knowing they survived. This flatters the
  equal-weight stock benchmark in particular and can distort the signals in either direction.
- **Pass or fail:** as above, for each signal.

## What the tests check (synthetic data, tests only)

- weights are dollar-neutral with gross exposure 1
- no look-ahead
- costs equal turnover times bps
- on pure random walks no signal has a Sharpe interval that excludes zero
- a planted persistent-trend market is found by momentum
- a download or cache with a missing ticker, a late start, a large gap or an early stop is rejected
- each extra analysis must be declared, runs once and is logged; the frozen result cannot be overwritten
- the rolling re-fit uses only data from before the year it trades
- every number in the Results section matches `results/*.json`, and the declarations are unchanged since the runs

The tests use simulated prices so they run offline. They say the code is correct, not that the signals work.

## Run (Windows, VS Code terminal)

```
git clone https://github.com/babitha0305/signal-back-test
cd signal-back-test
python -m venv .venv
.venv\Scripts\activate
pip install -e . pytest
pytest -q
python -m sbt.report
```

`sbt.report` checks the Results section against the JSON files, and `python -m sbt.plots` redraws the plots. Neither
scores anything. To repeat the frozen run, use `python -m sbt.run --out my_results`: the original is never
overwritten. Yahoo revises adjusted prices, so a fresh download may give slightly different figures.

## Results

**No signal shows evidence of an edge.** No signal's Sharpe interval lies above zero in the frozen test, and none
passes in any of the extra analyses. The intervals are wide, so this does not prove the signals have no edge, only
that this data does not show one.

Test period 2018-01-01 to 2026-12-30, 5 bps costs unless stated.
**Test-period evaluations logged: 5** (1 frozen run and 4 declared extra analyses).

### Main test: frozen signals against zero

| Row | Test Sharpe | Interval, 3 signals | Interval excludes zero |
|---|---|---|---|
| momentum | 0.115 | [-0.584, 0.788] | no |
| reversal | -0.167 | [-0.691, 0.456] | no |
| trend | -0.041 | [-0.719, 0.530] | no |

Intervals use alpha = 0.0167, a Bonferroni adjustment for three signals.

### Frozen run in full

| Row | Parameters | Train Sharpe | Test Sharpe | Interval, 3 signals | Ann. return | Ann. vol | Max drawdown | p vs equal weight |
|---|---|---|---|---|---|---|---|---|
| momentum | lookback=126 | 0.239 | 0.115 | [-0.584, 0.788] | 0.96% | 8.38% | -17.21% | 0.1250 |
| reversal | lookback=10 | 0.201 | -0.167 | [-0.691, 0.456] | -1.52% | 9.09% | -24.91% | 0.0320 |
| trend | window=100 | 0.063 | -0.041 | [-0.719, 0.530] | -0.34% | 8.38% | -24.10% | 0.1035 |

| Row | Test Sharpe | Ann. return | Ann. vol | Max drawdown |
|---|---|---|---|---|
| equal weight, long-only | 0.693 | 8.28% | 11.95% | -22.37% |

**The long-only comparison is not like for like.** The signals are dollar-neutral and pay costs. The benchmark is
fully invested in the market and pays none. The reversal p-value reflects underperformance, and does not pass
the 0.0167 threshold.

### Beta-hedged benchmark (`beta_hedged_benchmark`)

| Row | Train beta | Leftover test beta | Test Sharpe | Interval, 3 signals | Ann. return | Ann. vol | Max drawdown |
|---|---|---|---|---|---|---|---|
| equal weight, beta-hedged | 0.641 | -0.080 | -0.188 | [-0.819, 0.548] | -1.04% | 5.54% | -17.67% |

With its market exposure hedged, the equal-weight portfolio's interval also includes zero. The signals' gap to the
long-only benchmark should therefore be read mainly as market exposure they do not take.

![Equity curves](results/equity_curves.png)

### A: rolling re-fit (`rolling_refit_A`)

| Row | Parameter by year | Test Sharpe | Interval, 3 signals | Interval, all 21 | Ann. return | Ann. vol | Max drawdown | p vs equal weight | Pass |
|---|---|---|---|---|---|---|---|---|---|
| momentum | 126 (2018-2025), 252 (2026) | 0.079 | [-0.611, 0.768] | [-0.795, 1.007] | 0.68% | 8.52% | -17.21% | 0.0985 | no |
| reversal | 10 (2018-2026) | -0.167 | [-0.691, 0.456] | [-0.851, 0.659] | -1.52% | 9.09% | -24.91% | 0.0320 | no |
| trend | 100 (2018-2022), 200 (2023-2026) | 0.033 | [-0.634, 0.631] | [-0.832, 0.809] | 0.27% | 8.15% | -21.43% | 0.1355 | no |

No signal passes. Reversal kept the same parameter every year, so its result is identical to the frozen run.

### B: cost sensitivity (`cost_sensitivity_B`)

| Row | Test Sharpe | Interval, 3 signals | Interval, all 21 | Ann. return | Ann. vol | Max drawdown | p vs equal weight | Pass |
|---|---|---|---|---|---|---|---|---|
| momentum, 0 bps | 0.155 | [-0.545, 0.829] | [-0.702, 1.069] | 1.30% | 8.38% | -16.55% | 0.1505 | no |
| momentum, 5 bps | 0.115 | [-0.584, 0.788] | [-0.738, 1.028] | 0.96% | 8.38% | -17.21% | 0.1250 | no |
| momentum, 10 bps | 0.075 | [-0.623, 0.743] | [-0.777, 0.986] | 0.63% | 8.38% | -18.11% | 0.0980 | no |
| momentum, 20 bps | -0.004 | [-0.699, 0.659] | [-0.861, 0.888] | -0.03% | 8.38% | -19.88% | 0.0660 | no |
| reversal, 0 bps | 0.095 | [-0.440, 0.750] | [-0.601, 0.977] | 0.87% | 9.08% | -20.55% | 0.1330 | no |
| reversal, 5 bps | -0.167 | [-0.691, 0.456] | [-0.851, 0.659] | -1.52% | 9.09% | -24.91% | 0.0320 | no |
| reversal, 10 bps | -0.429 | [-0.955, 0.148] | [-1.105, 0.361] | -3.91% | 9.10% | -36.04% | 0.0040 | no |
| reversal, 20 bps | -0.946 | [-1.480, -0.409] | [-1.648, -0.237] | -8.68% | 9.17% | -57.55% | 0.0000 | no |
| trend, 0 bps | 0.010 | [-0.664, 0.582] | [-0.853, 0.766] | 0.09% | 8.38% | -22.90% | 0.1260 | no |
| trend, 5 bps | -0.041 | [-0.719, 0.530] | [-0.904, 0.714] | -0.34% | 8.38% | -24.10% | 0.1035 | no |
| trend, 10 bps | -0.091 | [-0.773, 0.479] | [-0.956, 0.662] | -0.77% | 8.38% | -25.29% | 0.0820 | no |
| trend, 20 bps | -0.193 | [-0.880, 0.384] | [-1.067, 0.566] | -1.62% | 8.39% | -27.68% | 0.0535 | no |

No signal passes at any cost level, including zero cost, so costs are not hiding an edge. Reversal trades the most and
is hurt the most: at 20 bps both of its intervals lie entirely below zero. A p-value of 0.0000 means that none of the
bootstrap resamples was as extreme. The 5 bps rows match the frozen run.

### C: second universe, 20 US stocks (`second_universe_C`)

| Row | Parameters | Train Sharpe | Test Sharpe | Interval, 3 signals | Interval, all 21 | Ann. return | Ann. vol | Max drawdown | p vs equal weight | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| momentum | lookback=126 | -0.397 | -0.311 | [-0.971, 0.393] | [-1.193, 0.553] | -3.11% | 10.02% | -36.34% | 0.0080 | no |
| reversal | lookback=10 | -0.335 | -0.300 | [-0.935, 0.382] | [-1.146, 0.617] | -3.18% | 10.60% | -36.53% | 0.0065 | no |
| trend | window=100 | -0.221 | 0.060 | [-0.677, 0.809] | [-0.871, 0.986] | 0.62% | 10.35% | -23.95% | 0.1010 | no |

| Row | Test Sharpe | Ann. return | Ann. vol | Max drawdown |
|---|---|---|---|---|
| equal weight, 20 stocks | 0.852 | 14.92% | 17.52% | -34.66% |

No signal passes. **Survivorship bias warning:** these stocks were picked knowing they survived, which flatters the
equal-weight stock benchmark in particular. That comparison is also long-only, so it is not like for like.

![Sharpe ratios with intervals](results/sharpe_intervals.png)

## Limitations

- **Repeated looks:** the test period has been scored 5 times. The extra analyses were declared before they ran, but after
  the frozen result was known, and they reuse the same dates. They are robustness checks, not fresh evidence.
- **Survivorship bias:** both universes contain only assets that still trade today. This is worst for the 20 stocks.
- **Fixed costs:** the main result assumes 5 bps for every asset and date. B varies the level, but it stays uniform.
- **No spread model:** bid-ask spreads, market impact and the cost of borrowing to short are ignored.
- **Small universe:** 11 ETFs and 20 stocks, daily data. The intervals are wide, so a modest edge could go undetected.
- **Benchmark:** the long-only benchmark is not like for like with dollar-neutral signals, and it pays no costs. The
  beta-hedged version removes only SPY exposure, using one fixed beta.
- **Sharpe ratios** use raw returns with no risk-free rate, which flatters the long-only benchmarks.
- Weights are held between rebalances without drift adjustment.
- Past performance on this sample does not imply that a signal works live.
