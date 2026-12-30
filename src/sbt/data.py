"""Price loading. Network access is only needed here, never in the tests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_TICKERS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "DBC", "VNQ"]

# Approximate first trading dates. A ticker may start this late, but not much later.
# Tickers not listed here are expected to have prices from the requested start.
FIRST_TRADED = {
    "SPY": "1993-01-29", "QQQ": "1999-03-10", "IWM": "2000-05-26", "EFA": "2001-08-27",
    "EEM": "2003-04-14", "TLT": "2002-07-30", "IEF": "2002-07-30", "LQD": "2002-07-30",
    "GLD": "2004-11-18", "DBC": "2006-02-06", "VNQ": "2004-09-29",
}
MAX_LATE_START_DAYS = 30  # calendar days after the expected first date
MAX_GAP_DAYS = 7  # calendar days between consecutive prices; long holiday weekends are shorter


def _require_all_tickers(prices: pd.DataFrame, tickers, source: str) -> None:
    """Raise if any requested ticker is absent or has no prices at all."""
    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise ValueError(f"No prices for {', '.join(missing)} in {source}. Refusing to run on a partial universe.")


def _require_full_history(prices: pd.DataFrame, tickers, start, source: str) -> None:
    """Raise if any ticker starts much later than expected, has a large gap, or stops early."""
    problems = []
    last = prices.index.max()
    for t in tickers:
        dates = prices[t].dropna().index.sort_values()
        expected = max(pd.Timestamp(start), pd.Timestamp(FIRST_TRADED.get(t, start)))
        if (dates[0] - expected).days > MAX_LATE_START_DAYS:
            problems.append(f"{t} starts {dates[0].date()}, expected about {expected.date()}")
        for before, after in zip(dates[:-1], dates[1:]):
            if (after - before).days > MAX_GAP_DAYS:
                problems.append(f"{t} has no prices between {before.date()} and {after.date()}")
        if (last - dates[-1]).days > MAX_GAP_DAYS:
            problems.append(f"{t} stops {dates[-1].date()}, but the data runs to {last.date()}")
    if problems:
        raise ValueError(f"Incomplete price history in {source}: {'; '.join(problems)}.")


def load_prices(tickers=DEFAULT_TICKERS, start="2005-01-01", end=None, cache="data/prices.csv") -> pd.DataFrame:
    """Daily adjusted closes for ETFs from Yahoo Finance via yfinance, cached to CSV.

    Raises ValueError if any ticker has no data, starts much later than expected, has a
    large gap or stops early; an incomplete download is never cached.
    """
    cache_path = Path(cache)
    if cache_path.exists():
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        source = f"cache {cache_path} (delete it to download again)"
        _require_all_tickers(prices, tickers, source)
        _require_full_history(prices, tickers, start, source)
        return prices
    import yfinance as yf  # imported here so tests do not need it

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna(how="all")
    source = "the Yahoo Finance download (try again)"
    _require_all_tickers(prices, tickers, source)
    _require_full_history(prices, tickers, start, source)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


def clean_prices(prices: pd.DataFrame, min_history: int = 300) -> pd.DataFrame:
    """Drop assets with too little history, forward-fill short gaps only."""
    prices = prices.sort_index()
    prices = prices.loc[:, prices.notna().sum() >= min_history]
    return prices.ffill(limit=3)
