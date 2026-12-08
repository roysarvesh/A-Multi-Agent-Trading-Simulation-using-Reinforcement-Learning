"""Technical indicators implemented with pandas/numpy only (no `ta` dependency).

Every indicator at row ``t`` uses only data from rows ``<= t`` (rolling/ewm are causal),
so none of them leaks future information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # all gains => RSI 100; flat => 50
    out = out.where(avg_loss != 0.0, 100.0)
    out = out.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return out.where(avg_gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    width = (upper - lower)
    pctb = (close - lower) / width.replace(0.0, np.nan)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_pctb": pctb})


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def realized_vol(close: pd.Series, n: int = 20) -> pd.Series:
    """Rolling std of daily log returns (per-bar, not annualised)."""
    return np.log(close).diff().rolling(n, min_periods=n).std(ddof=1)


def zscore(close: pd.Series, n: int = 20) -> pd.Series:
    m = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return (close - m) / sd.replace(0.0, np.nan)


def donchian(df: pd.DataFrame, n: int = 55) -> pd.DataFrame:
    """Channel built from PRIOR n bars (shifted by 1) so a breakout is observable at the close."""
    return pd.DataFrame({
        "dc_high": df["High"].rolling(n, min_periods=n).max().shift(1),
        "dc_low": df["Low"].rolling(n, min_periods=n).min().shift(1),
    })


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with all indicator columns attached (same index; NaN warm-up rows retained)."""
    out = df.copy()
    c = out["Close"]
    out["sma_10"], out["sma_20"], out["sma_50"], out["sma_200"] = sma(c, 10), sma(c, 20), sma(c, 50), sma(c, 200)
    out["ema_12"], out["ema_26"] = ema(c, 12), ema(c, 26)
    out["rsi"] = rsi(c, 14)
    out = out.join(macd(c))
    out = out.join(bollinger(c))
    out["atr"] = atr(out, 14)
    out["atr_pct"] = out["atr"] / c
    out["vol_20"] = realized_vol(c, 20)
    out["zscore_20"] = zscore(c, 20)
    out = out.join(donchian(out, 55))
    return out
