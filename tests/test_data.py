import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sbt.data import load_prices

TICKERS = ["AAA", "BBB"]


def frame(**columns):
    return pd.DataFrame(columns, index=pd.bdate_range("2020-01-01", periods=3, name="Date"))


def fake_download(monkeypatch, close):
    raw = pd.concat({"Close": close}, axis=1)
    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **k: raw))


@pytest.mark.parametrize("bad", [frame(AAA=[1.0, 2.0, 3.0], BBB=[np.nan] * 3), frame(AAA=[1.0, 2.0, 3.0])])
def test_incomplete_download_raises_and_is_not_cached(monkeypatch, tmp_path, bad):
    fake_download(monkeypatch, bad)
    cache = tmp_path / "prices.csv"
    with pytest.raises(ValueError, match="BBB"):
        load_prices(TICKERS, cache=cache)
    assert not cache.exists()


def test_incomplete_cache_raises(tmp_path):
    cache = tmp_path / "prices.csv"
    frame(AAA=[1.0, 2.0, 3.0], BBB=[np.nan] * 3).to_csv(cache)
    with pytest.raises(ValueError, match="BBB"):
        load_prices(TICKERS, cache=cache)


def test_complete_download_is_cached_even_if_a_ticker_starts_late(monkeypatch, tmp_path):
    fake_download(monkeypatch, frame(AAA=[1.0, 2.0, 3.0], BBB=[np.nan, 5.0, 6.0]))
    cache = tmp_path / "prices.csv"
    first = load_prices(TICKERS, start="2020-01-01", cache=cache)
    assert cache.exists()
    pd.testing.assert_frame_equal(first, load_prices(TICKERS, start="2020-01-01", cache=cache), check_freq=False)


def history(missing):
    """SPY and DBC from 2005 to 2007, with DBC missing over the given date slices."""
    idx = pd.bdate_range("2005-01-03", "2007-12-31", name="Date")
    prices = pd.DataFrame(100.0, index=idx, columns=["SPY", "DBC"])
    for first, last in missing:
        prices.loc[first:last, "DBC"] = np.nan
    return prices


BEFORE_DBC = ("2005-01-03", "2006-02-05")
BAD_HISTORIES = [
    ([("2005-01-03", "2006-12-31")], ["DBC", "2007-01-01", "2006-02-06"]),  # starts late
    ([BEFORE_DBC, ("2006-08-01", "2006-08-31")], ["DBC", "2006-07-31", "2006-09-01"]),  # gap
    ([BEFORE_DBC, ("2007-10-01", "2007-12-31")], ["DBC", "2007-09-28", "2007-12-31"]),  # stops early
]


@pytest.mark.parametrize("from_cache", [False, True])
@pytest.mark.parametrize("missing, expected", BAD_HISTORIES, ids=["late start", "gap", "stops early"])
def test_partial_history_raises_with_ticker_and_dates(monkeypatch, tmp_path, missing, expected, from_cache):
    cache = tmp_path / "prices.csv"
    if from_cache:
        history(missing).to_csv(cache)
    else:
        fake_download(monkeypatch, history(missing))
    with pytest.raises(ValueError) as err:
        load_prices(["SPY", "DBC"], cache=cache)
    assert all(text in str(err.value) for text in expected)
    assert "SPY" not in str(err.value)
    assert cache.exists() == from_cache


def test_etf_launched_later_and_short_gap_are_accepted(monkeypatch, tmp_path):
    fake_download(monkeypatch, history([BEFORE_DBC, ("2006-08-01", "2006-08-02")]))
    prices = load_prices(["SPY", "DBC"], cache=tmp_path / "prices.csv")
    assert prices["DBC"].first_valid_index() == pd.Timestamp("2006-02-06")
