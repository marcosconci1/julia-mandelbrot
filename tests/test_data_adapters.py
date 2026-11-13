"""Offline tests for provider parsing and the on-disk price cache."""

from datetime import datetime, timezone
import os
import time

import pandas as pd
import pytest

from julia_mandelbrot import data_adapters as adapters
from julia_mandelbrot.data_adapters import (
    BinanceAdapter,
    DataAdapterError,
    PriceSeries,
    YahooFinanceAdapter,
)


def _mock_payload(monkeypatch, payload):
    def request(url):
        return payload

    monkeypatch.setattr(adapters, "_http_json", request)


def test_yahoo_maps_daily_ohlcv_and_utc_index(monkeypatch):
    _mock_payload(
        monkeypatch,
        {"chart": {"result": [{"timestamp": [1704067200], "indicators": {"quote": [{
            "open": [10], "high": [12], "low": [9], "close": [11], "volume": [100],
        }]}}], "error": None}},
    )
    series = YahooFinanceAdapter(cache_dir="/tmp/no-cache").fetch("ABC", "2024-01-01", "2024-01-03")
    assert list(series.data.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert list(series.data.iloc[0]) == [10, 12, 9, 11, 100]
    assert str(series.data.index.tz) == "UTC"
    assert series.source == "yahoo"


def test_binance_maps_klines(monkeypatch):
    _mock_payload(monkeypatch, [[1704067200000, "10", "12", "9", "11", "100", 0]])
    series = BinanceAdapter(cache_dir="/tmp/no-cache").fetch("btcusdt", "2024-01-01", "2024-01-03")
    assert list(series.data.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert list(series.data.iloc[0]) == [10, 12, 9, 11, 100]
    assert series.source == "binance"


@pytest.mark.parametrize("payload", [{"chart": {"result": None, "error": None}}, {"chart": {"result": [{"timestamp": [], "indicators": {}}], "error": None}}])
def test_yahoo_malformed_or_empty_response_is_clear(monkeypatch, payload):
    _mock_payload(monkeypatch, payload)
    with pytest.raises(DataAdapterError, match="Yahoo"):
        YahooFinanceAdapter(cache_dir="/tmp/no-cache").fetch("ABC", "2024-01-01", "2024-01-03")


def test_binance_malformed_response_is_clear(monkeypatch):
    _mock_payload(monkeypatch, [[1, "bad"]])
    with pytest.raises(DataAdapterError, match="Binance"):
        BinanceAdapter(cache_dir="/tmp/no-cache").fetch("BTCUSDT", "2024-01-01", "2024-01-03")


def test_cache_roundtrip_and_fresh_cache_precedes_network(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        [[1, 2, 0.5, 1.5, 10]],
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.DatetimeIndex([datetime(2024, 1, 1, tzinfo=timezone.utc)], name="Date"),
    )
    adapter = YahooFinanceAdapter(cache_dir=tmp_path)
    calls = []

    def fetch(ticker, start, end, *, interval="1d"):
        calls.append(ticker)
        return PriceSeries(frame, "yahoo")

    monkeypatch.setattr(adapter, "fetch", fetch)
    first = adapter.get_prices("ABC", "2024-01-01", "2024-01-02")
    second = adapter.get_prices("ABC", "2024-01-01", "2024-01-02")
    assert calls == ["ABC"]
    pd.testing.assert_frame_equal(first.data, second.data)
    assert list(tmp_path.glob("*.csv"))


def test_cache_staleness_and_refresh_override(tmp_path, monkeypatch):
    frame = pd.DataFrame([[1, 2, 0.5, 1.5, 10]], columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex(["2024-01-01"], tz="UTC"))
    adapter = YahooFinanceAdapter(cache_dir=tmp_path, max_age_days=10)
    calls = []

    def fetch(*args, **kwargs):
        calls.append(True)
        return PriceSeries(frame, "yahoo")

    monkeypatch.setattr(adapter, "fetch", fetch)
    adapter.get_prices("ABC", "2024-01-01", "2024-01-02")
    cache_path = next(tmp_path.glob("*.csv"))
    old = time.time() - 3 * 86400
    os.utime(cache_path, (old, old))
    adapter.get_prices("ABC", "2024-01-01", "2024-01-02", max_age_days=1)
    adapter.get_prices("ABC", "2024-01-01", "2024-01-02", refresh=True)
    assert len(calls) == 3

