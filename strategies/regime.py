"""Causal market-regime detection (bullish / bearish / sideways / high-volatility)."""
from __future__ import annotations

import numpy as np
import pandas as pd

REGIMES = ("bullish", "bearish", "sideways", "high_volatility")


def detect_regimes(f: pd.DataFrame, vol_quantile: float = 0.8, vol_window: int = 250) -> pd.Series:
    """Label every bar using only data up to that bar.

    high_volatility : 20-bar volatility above its trailing ``vol_quantile`` quantile (overrides trend)
    bullish         : close > SMA50 and SMA20 > SMA50 and 60-bar return > 0
    bearish         : close < SMA50 and SMA20 < SMA50 and 60-bar return < 0
    sideways        : everything else
    Needs the columns produced by ``build_features`` (vol_20, sma_20, sma_50, Close).
    """
    c = f["Close"]
    vol = f["vol_20"]
    hv = vol > vol.rolling(vol_window, min_periods=40).quantile(vol_quantile)
    r60 = c / c.shift(60) - 1.0
    bull = (c > f["sma_50"]) & (f["sma_20"] > f["sma_50"]) & (r60 > 0)
    bear = (c < f["sma_50"]) & (f["sma_20"] < f["sma_50"]) & (r60 < 0)
    out = pd.Series("sideways", index=f.index, name="regime")
    out[bull] = "bullish"
    out[bear] = "bearish"
    out[hv.fillna(False)] = "high_volatility"
    return out


def regime_performance(returns: pd.Series, regimes: pd.Series, periods_per_year: int = 252) -> pd.DataFrame:
    """Mean/vol/hit-rate of strategy returns by the regime in force on the *previous* close
    (the regime a decision-maker could actually observe)."""
    reg = regimes.shift(1).reindex(returns.index)
    rows = []
    for name, g in returns.groupby(reg):
        rows.append({"regime": name, "bars": len(g), "avg_return_pct": g.mean() * 100,
                     "ann_vol_pct": g.std(ddof=1) * np.sqrt(periods_per_year) * 100 if len(g) > 1 else 0.0,
                     "positive_bars_pct": (g > 0).mean() * 100})
    return pd.DataFrame(rows).set_index("regime") if rows else pd.DataFrame()
