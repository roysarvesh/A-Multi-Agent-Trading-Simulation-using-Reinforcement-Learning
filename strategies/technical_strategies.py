"""Traditional (rule-based) strategies, used as baselines to compare against the RL agents.

Each strategy maps an indicator frame (``environment.features.build_features`` output) to a
*desired position* series: 1 = want to be long, 0 = want to be flat. Signals at row ``t`` use
only data up to the close of bar ``t`` (state machines iterate forward only). The engine then
executes at the next open, so there is no look-ahead.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from environment.trading_engine import BUY, HOLD, SELL


def _state_machine(enter: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Hysteresis: go long on ``enter``, go flat on ``exit_``, otherwise keep the previous state."""
    pos = np.zeros(len(enter), dtype=np.int8)
    state = 0
    for i in range(len(enter)):
        if state == 0 and enter[i]:
            state = 1
        elif state == 1 and exit_[i]:
            state = 0
        pos[i] = state
    return pos


def _s(arr, index) -> pd.Series:
    return pd.Series(arr, index=index, name="signal").astype(int)


def _nz(x: pd.Series) -> np.ndarray:
    return x.fillna(np.nan).to_numpy(float)


def rsi_strategy(f: pd.DataFrame, buy_below: float = 30.0, sell_above: float = 60.0) -> pd.Series:
    r = _nz(f["rsi"])
    return _s(_state_machine(r < buy_below, r > sell_above), f.index)


def macd_crossover(f: pd.DataFrame) -> pd.Series:
    m, s = _nz(f["macd"]), _nz(f["macd_signal"])
    return _s(_state_machine(m > s, m < s), f.index)


def ma_crossover(f: pd.DataFrame, fast: str = "sma_20", slow: str = "sma_50") -> pd.Series:
    a, b = _nz(f[fast]), _nz(f[slow])
    return _s(_state_machine(a > b, a < b), f.index)


def bollinger_bands(f: pd.DataFrame) -> pd.Series:
    c = f["Close"].to_numpy(float)
    return _s(_state_machine(c < _nz(f["bb_lower"]), c >= _nz(f["bb_mid"])), f.index)


def momentum_strategy(f: pd.DataFrame, lookback: int = 60) -> pd.Series:
    c = f["Close"]
    mom = (c / c.shift(lookback) - 1.0).to_numpy(float)
    return _s(_state_machine(mom > 0.0, mom < 0.0), f.index)


def mean_reversion_strategy(f: pd.DataFrame, entry_z: float = -1.5, exit_z: float = 0.0) -> pd.Series:
    z = _nz(f["zscore_20"])
    return _s(_state_machine(z < entry_z, z > exit_z), f.index)


def volatility_strategy(f: pd.DataFrame) -> pd.Series:
    """Hold only in calm uptrends: price above SMA50 and volatility below its trailing median."""
    vol = f["vol_20"]
    calm = (vol < vol.rolling(120, min_periods=30).median()).to_numpy()
    up = (f["Close"] > f["sma_50"]).to_numpy()
    enter = calm & up
    exit_ = (~up) | (vol > vol.rolling(120, min_periods=30).quantile(0.8)).to_numpy()
    return _s(_state_machine(enter, exit_), f.index)


def trend_following(f: pd.DataFrame, entry: int = 55, exit_n: int = 20) -> pd.Series:
    """Donchian breakout: enter above prior ``entry``-bar high, exit below prior ``exit_n``-bar low."""
    up = f["High"].rolling(entry, min_periods=entry).max().shift(1)
    dn = f["Low"].rolling(exit_n, min_periods=exit_n).min().shift(1)
    c = f["Close"]
    return _s(_state_machine((c > up).to_numpy(), (c < dn).to_numpy()), f.index)


def buy_and_hold(f: pd.DataFrame) -> pd.Series:
    return _s(np.ones(len(f), dtype=np.int8), f.index)


STRATEGIES: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "Buy & Hold": buy_and_hold,
    "RSI": rsi_strategy,
    "MACD Crossover": macd_crossover,
    "MA Crossover": ma_crossover,
    "Bollinger Bands": bollinger_bands,
    "Momentum": momentum_strategy,
    "Mean Reversion": mean_reversion_strategy,
    "Volatility": volatility_strategy,
    "Trend Following": trend_following,
}


class SignalPolicy:
    """Turn a desired-position series into engine actions (BUY until sized up, SELL to go flat)."""

    def __init__(self, signal: pd.Series, name: str = "rule"):
        self.signal = signal.to_numpy(int)
        self.name = name

    def act(self, obs, engine) -> int:
        want = self.signal[engine.t]
        if want == 1:
            # keep BUYing until the engine's exposure cap / sizing rules reject further buys
            room = engine.limits.max_exposure * engine.equity - engine.position_value
            return BUY if room > engine.execution.min_trade_notional and not engine.halt_buys else HOLD
        return SELL if engine.units > 0 else HOLD


class RLPolicy:
    """Wraps anything with ``predict(obs, deterministic=True) -> (action, state)`` (SB3-style)."""

    def __init__(self, model, name: str = "rl"):
        self.model, self.name = model, name

    def act(self, obs, engine) -> int:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(np.asarray(action).item())
