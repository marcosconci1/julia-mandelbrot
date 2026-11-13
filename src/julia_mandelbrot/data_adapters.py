"""Public daily price data adapters and a small file based cache."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
_YAHOO_ROOT = "https://query1.finance.yahoo.com/v8/finance/chart/"
_BINANCE_URL = "https://api.binance.com/api/v3/klines"


class DataAdapterError(ValueError):
    """Raised when a provider response cannot be read as daily prices."""


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Daily OHLCV data with a UTC date index and provider identity."""

    data: pd.DataFrame
    source: str

    def __post_init__(self) -> None:
        frame = self.data.copy()
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise DataAdapterError("PriceSeries index must be a DatetimeIndex")
        if frame.index.tz is None:
            frame.index = frame.index.tz_localize("UTC")
        else:
            frame.index = frame.index.tz_convert("UTC")
        missing = set(_COLUMNS).difference(frame.columns)
        if missing:
            raise DataAdapterError(f"PriceSeries is missing columns: {', '.join(sorted(missing))}")
        frame = frame.loc[:, _COLUMNS].sort_index()
        frame.index.name = "Date"
        object.__setattr__(self, "data", frame)

    @property
    def frame(self) -> pd.DataFrame:
        """Alias for callers that prefer an explicit frame name."""
        return self.data


def _default_cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME")
    return Path(root) / "julia-mandelbrot" if root else Path.home() / ".cache" / "julia-mandelbrot"


class _CachedAdapter:
    source = ""

    def __init__(self, cache_dir: str | Path | None = None, max_age_days: float = 1.0):
        if max_age_days < 0:
            raise ValueError("max_age_days must be non-negative")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
        self.max_age_days = float(max_age_days)

    def _cache_path(self, ticker: str, interval: str) -> Path:
        identity = f"{self.source}\0{ticker.upper()}\0{interval}"
        key = hashlib.sha256(identity.encode()).hexdigest()
        return self.cache_dir / f"{key}.csv"

    def get_prices(
        self,
        ticker: str,
        start: date | datetime | str,
        end: date | datetime | str,
        *,
        interval: str = "1d",
        max_age_days: float | None = None,
        refresh: bool = False,
    ) -> PriceSeries:
        """Return cached prices when fresh, otherwise fetch and atomically cache."""
        path = self._cache_path(ticker, interval)
        age_limit = self.max_age_days if max_age_days is None else max_age_days
        if age_limit < 0:
            raise ValueError("max_age_days must be non-negative")
        if not refresh and path.is_file() and time.time() - path.stat().st_mtime <= age_limit * 86400:
            try:
                cached = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
                return PriceSeries(cached, self.source)
            except (OSError, ValueError, KeyError, pd.errors.ParserError):
                # A damaged cache is treated as a miss and replaced on success.
                pass

        result = self.fetch(ticker, start, end, interval=interval)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as tmp:
                temp_name = tmp.name
                result.data.to_csv(tmp, index_label="Date", date_format="%Y-%m-%dT%H:%M:%S%z")
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(temp_name, path)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
        return result

    def fetch(self, ticker: str, start: date | datetime | str, end: date | datetime | str, *, interval: str = "1d") -> PriceSeries:
        raise NotImplementedError


def _epoch(value: date | datetime | str) -> int:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, datetime.min.time(), tzinfo=timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return int(value.timestamp())


def _http_json(url: str) -> Any:
    request = Request(url, headers={"User-Agent": "julia-mandelbrot/0.1"})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 1:
                raise DataAdapterError(f"Provider HTTP error {exc.code}") from exc
        except (URLError, TimeoutError) as exc:
            if attempt == 1:
                raise DataAdapterError(f"Provider request failed: {exc.reason if isinstance(exc, URLError) else exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataAdapterError("Provider returned invalid JSON") from exc
        time.sleep(0.25 * (attempt + 1))
    raise DataAdapterError("Provider request failed")


class YahooFinanceAdapter(_CachedAdapter):
    """Daily equities and FX from Yahoo Finance's public chart endpoint."""

    source = "yahoo"

    def fetch(self, ticker: str, start: date | datetime | str, end: date | datetime | str, *, interval: str = "1d") -> PriceSeries:
        params = urlencode({"interval": interval, "period1": _epoch(start), "period2": _epoch(end)})
        payload = _http_json(f"{_YAHOO_ROOT}{ticker}?{params}")
        try:
            result = payload["chart"]["result"][0]
            timestamps = result["timestamp"]
            quote = result["indicators"]["quote"][0]
            if not timestamps:
                raise DataAdapterError(f"Yahoo returned no price rows for {ticker}")
            frame = pd.DataFrame({name: quote[key] for name, key in zip(_COLUMNS, ("open", "high", "low", "close", "volume"))}, index=pd.to_datetime(timestamps, unit="s", utc=True))
            frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        except DataAdapterError:
            raise
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            description = payload.get("chart", {}).get("error") if isinstance(payload, dict) else None
            raise DataAdapterError(f"Malformed Yahoo response for {ticker}: {description or exc}") from exc
        if frame.empty:
            raise DataAdapterError(f"Yahoo response contains no usable OHLC rows for {ticker}")
        return PriceSeries(frame, self.source)


class BinanceAdapter(_CachedAdapter):
    """Daily cryptocurrency klines from Binance's public API."""

    source = "binance"

    def fetch(self, ticker: str, start: date | datetime | str, end: date | datetime | str, *, interval: str = "1d") -> PriceSeries:
        params = urlencode({"symbol": ticker.upper(), "interval": interval, "startTime": _epoch(start) * 1000, "endTime": _epoch(end) * 1000})
        payload = _http_json(f"{_BINANCE_URL}?{params}")
        try:
            if not isinstance(payload, list) or not payload:
                raise DataAdapterError(f"Binance returned no price rows for {ticker}")
            rows = []
            dates = []
            for item in payload:
                if not isinstance(item, list) or len(item) < 6:
                    raise DataAdapterError(f"Malformed Binance kline for {ticker}")
                dates.append(pd.to_datetime(item[0], unit="ms", utc=True))
                rows.append([float(item[i]) for i in (1, 2, 3, 4, 5)])
            frame = pd.DataFrame(rows, columns=_COLUMNS, index=pd.DatetimeIndex(dates))
        except DataAdapterError:
            raise
        except (TypeError, ValueError, IndexError) as exc:
            raise DataAdapterError(f"Malformed Binance response for {ticker}: {exc}") from exc
        return PriceSeries(frame, self.source)
