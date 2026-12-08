"""Modular market-data layer.

Three kinds of data are kept strictly separate and labelled as such:

1. HISTORICAL        - a fixed, closed date range of OHLCV bars.
2. LATEST_AVAILABLE  - most recent bars the provider returns. For Yahoo Finance
                       these are end-of-day (or delayed intraday) bars - NOT real time.
3. SIMULATED_LIVE    - historical bars replayed one at a time. Clearly labelled as a
                       simulation. True live streaming needs a streaming API and is
                       not implemented (``MarketDataService.live_stream`` raises).

Providers are pluggable: subclass ``MarketDataProvider`` and pass it to
``MarketDataService`` to integrate another API (Alpaca, Polygon, Binance, ...).
"""
from __future__ import annotations

import hashlib
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import CACHE_DIR
from data.data_validation import DataValidationError, ValidationReport, validate_and_clean

log = logging.getLogger(__name__)


class DataKind(str, Enum):
    HISTORICAL = "historical"
    LATEST_AVAILABLE = "latest_available"
    SIMULATED_LIVE = "simulated_live"


class LiveStreamUnavailable(RuntimeError):
    """Raised when true live streaming is requested but no streaming provider is configured."""


class MarketDataError(RuntimeError):
    pass


@dataclass
class MarketData:
    symbol: str
    df: pd.DataFrame
    kind: DataKind
    source: str
    fetched_at: datetime
    report: ValidationReport
    from_cache: bool = False
    notes: list = field(default_factory=list)

    @property
    def start(self):
        return self.df.index[0]

    @property
    def end(self):
        return self.df.index[-1]

    @property
    def label(self) -> str:
        if self.kind == DataKind.HISTORICAL:
            return f"HISTORICAL data ({self.source}) {self.start.date()} to {self.end.date()}"
        if self.kind == DataKind.LATEST_AVAILABLE:
            return (f"LATEST AVAILABLE data ({self.source}) - last bar {self.end.date()}; "
                    "end-of-day/delayed, NOT real-time")
        return f"SIMULATED LIVE replay of historical data ({self.source}) - not real-time"


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
class MarketDataProvider(ABC):
    name = "abstract"

    @abstractmethod
    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Return raw OHLCV (Open/High/Low/Close/Volume) indexed by date. ``end`` is inclusive."""


class YahooProvider(MarketDataProvider):
    """Yahoo Finance via the optional ``yfinance`` package (daily bars, adjusted prices)."""

    name = "yahoo"

    def fetch(self, symbol, start, end):
        try:
            import yfinance as yf
        except ImportError as exc:
            raise MarketDataError("yfinance is not installed (pip install yfinance)") from exc
        # yfinance 'end' is exclusive -> add one day
        df = yf.download(symbol, start=str(start), end=str(end + timedelta(days=1)),
                         interval="1d", auto_adjust=True, progress=False)
        if df is None or df.empty:
            raise MarketDataError(f"Yahoo returned no data for {symbol}")
        return df


class CSVProvider(MarketDataProvider):
    """Reads ``<dir>/<SYMBOL>.csv`` with a Date column. Useful offline / for other vendors' exports."""

    name = "csv"

    def __init__(self, directory):
        self.directory = Path(directory)

    def fetch(self, symbol, start, end):
        path = self.directory / f"{symbol}.csv"
        if not path.exists():
            raise MarketDataError(f"CSV not found: {path}")
        df = pd.read_csv(path, parse_dates=[0], index_col=0)
        return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]


class SyntheticProvider(MarketDataProvider):
    """Regime-switching geometric Brownian motion. **Simulated data, not market data.**

    For offline development, demos and tests only. Deterministic per (symbol, seed).
    """

    name = "synthetic(SIMULATED)"

    def __init__(self, seed: int = 7, crypto_calendar: bool = False):
        self.seed = seed
        self.crypto_calendar = crypto_calendar

    def fetch(self, symbol, start, end):
        freq = "D" if (self.crypto_calendar or symbol.endswith("-USD")) else "B"
        idx = pd.date_range(start, end, freq=freq)
        n = len(idx)
        if n < 5:
            raise MarketDataError("synthetic range too short")
        h = int(hashlib.md5(symbol.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(self.seed + h % 10_000)
        # 3 regimes: bull, bear, sideways-volatile; Markov switching
        mu = np.array([0.0007, -0.0008, 0.0001])
        sig = np.array([0.010, 0.020, 0.014])
        trans = np.array([[0.985, 0.005, 0.010], [0.015, 0.975, 0.010], [0.015, 0.010, 0.975]])
        state = 0
        rets = np.empty(n)
        for i in range(n):
            state = rng.choice(3, p=trans[state])
            rets[i] = rng.normal(mu[state], sig[state])
        close = 100.0 * np.exp(np.cumsum(rets))
        open_ = np.empty(n)
        open_[0] = 100.0
        open_[1:] = close[:-1] * np.exp(rng.normal(0, 0.003, n - 1))
        spread = np.abs(rng.normal(0.006, 0.003, n))
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        vol = rng.lognormal(mean=15, sigma=0.4, size=n)
        return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


# ---------------------------------------------------------------------------
# Simulated live feed
# ---------------------------------------------------------------------------
class SimulatedLiveFeed:
    """Replays historical bars one at a time. Always labelled SIMULATED."""

    label = "SIMULATED LIVE MODE - replaying historical bars (not real-time market data)"

    def __init__(self, data: MarketData, start_index: int = 0):
        self._df = data.df
        self.symbol = data.symbol
        self.i = max(0, start_index)

    def __len__(self):
        return len(self._df)

    @property
    def exhausted(self) -> bool:
        return self.i >= len(self._df)

    def next_bar(self) -> Optional[pd.Series]:
        if self.exhausted:
            return None
        bar = self._df.iloc[self.i]
        self.i += 1
        return bar

    def history(self) -> pd.DataFrame:
        """Only bars already 'seen' - never future bars."""
        return self._df.iloc[: self.i]


# ---------------------------------------------------------------------------
# Service (cache + refresh + validation)
# ---------------------------------------------------------------------------
class MarketDataService:
    def __init__(self, provider: Optional[MarketDataProvider] = None, cache_dir: Path | str = CACHE_DIR,
                 cache_ttl_hours: float = 6.0, use_cache: bool = True):
        self.provider = provider or YahooProvider()
        self.cache_dir = Path(cache_dir)
        self.cache_ttl = cache_ttl_hours * 3600
        self.use_cache = use_cache

    # -- cache helpers -------------------------------------------------
    def _cache_path(self, symbol: str, start: date, end: date) -> Path:
        safe = symbol.replace("/", "_")
        return self.cache_dir / f"{self.provider.name.split('(')[0]}_{safe}_{start}_{end}.csv"

    def _cache_is_fresh(self, path: Path, end: date) -> bool:
        if not path.exists():
            return False
        # Closed historical ranges never go stale; ranges touching "today" expire by TTL.
        if end < date.today() - timedelta(days=1):
            return True
        return (time.time() - path.stat().st_mtime) < self.cache_ttl

    def _load(self, symbol, start, end, kind, force_refresh) -> MarketData:
        if start >= end:
            raise MarketDataError("start date must be before end date")
        if end > date.today():
            end = date.today()
        path = self._cache_path(symbol, start, end)
        notes: list = []
        raw = None
        from_cache = False
        if self.use_cache and not force_refresh and self._cache_is_fresh(path, end):
            try:
                raw = pd.read_csv(path, parse_dates=[0], index_col=0)
                from_cache = True
            except Exception as exc:
                log.warning("corrupt cache %s (%s); refetching", path, exc)
        if raw is None:
            try:
                raw = self.provider.fetch(symbol, start, end)
                if self.use_cache:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    clean_raw = raw.copy()
                    if isinstance(clean_raw.columns, pd.MultiIndex):
                        clean_raw.columns = clean_raw.columns.get_level_values(0)
                    clean_raw.to_csv(path)
            except Exception as exc:
                if self.use_cache and path.exists():
                    log.warning("fetch failed (%s); using STALE cache %s", exc, path)
                    raw = pd.read_csv(path, parse_dates=[0], index_col=0)
                    from_cache = True
                    notes.append(f"provider failed ({exc}); showing stale cached data")
                else:
                    raise MarketDataError(f"could not fetch {symbol}: {exc}") from exc
        try:
            df, rep = validate_and_clean(raw)
        except DataValidationError as exc:
            raise MarketDataError(f"{symbol}: data failed validation: {exc}") from exc
        return MarketData(symbol=symbol, df=df, kind=kind, source=self.provider.name,
                          fetched_at=datetime.now(), report=rep, from_cache=from_cache, notes=notes)

    # -- public API ------------------------------------------------------
    def get_historical(self, symbol: str, start: date | str, end: date | str, force_refresh: bool = False) -> MarketData:
        return self._load(symbol, pd.Timestamp(start).date(), pd.Timestamp(end).date(),
                          DataKind.HISTORICAL, force_refresh)

    def get_latest(self, symbol: str, lookback_days: int = 730, force_refresh: bool = False) -> MarketData:
        """Most recent bars available from the provider. Daily bars => NOT real time."""
        end = date.today()
        return self._load(symbol, end - timedelta(days=lookback_days), end,
                          DataKind.LATEST_AVAILABLE, force_refresh)

    def simulated_live(self, data: MarketData, start_index: int = 0) -> SimulatedLiveFeed:
        sim = MarketData(symbol=data.symbol, df=data.df, kind=DataKind.SIMULATED_LIVE, source=data.source,
                         fetched_at=data.fetched_at, report=data.report, from_cache=data.from_cache)
        return SimulatedLiveFeed(sim, start_index)

    def live_stream(self, symbol: str):
        raise LiveStreamUnavailable(
            "True live streaming needs a streaming API (e.g. Alpaca/Polygon/Binance websocket) and is not "
            "configured. Use the simulated live mode, which replays historical bars and is labelled as such.")


def split_chronological(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2):
    """Chronological train/val/test split with no shuffling and no overlap."""
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))
    if i1 < 30 or i2 - i1 < 10 or n - i2 < 10:
        raise ValueError(f"dataset too small to split ({n} rows)")
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
