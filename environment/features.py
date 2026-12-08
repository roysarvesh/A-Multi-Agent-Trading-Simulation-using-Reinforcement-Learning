"""Normalised, causal market features for RL agents.

All transforms are *fixed* functions of past data (rolling windows / constant scales), so no
statistics are fitted on the whole dataset: train/val/test slices can be cut from the same
feature frame without leakage. Values are clipped to [-CLIP, CLIP].
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from strategies.indicators import compute_indicators

CLIP = 5.0
WARMUP = 60  # rows dropped from the head of a feature frame

MARKET_FEATURES = (
    "ret_1", "ret_5", "ret_20", "ret_60",
    "rsi", "macd_hist", "bb_pctb", "zscore_20",
    "dist_sma20", "dist_sma50", "dist_sma200", "trend_strength",
    "vol_20", "atr_pct", "volume_z",
)

PORTFOLIO_FEATURES = ("cash_frac", "exposure", "unrealized_pnl", "bars_held", "drawdown", "in_position")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return OHLCV + indicators + normalised feature columns (``MARKET_FEATURES``).

    The first ``WARMUP`` rows are dropped. Features with longer look-back (SMA200) are 0
    (neutral) until they become available.
    """
    ind = compute_indicators(df)
    c = ind["Close"]
    logc = np.log(c)
    vol = ind["vol_20"].clip(lower=1e-4)

    f = pd.DataFrame(index=ind.index)
    for k in (1, 5, 20, 60):
        f[f"ret_{k}"] = (logc - logc.shift(k)) / (vol * np.sqrt(k))
    f["rsi"] = (ind["rsi"] - 50.0) / 25.0
    f["macd_hist"] = ind["macd_hist"] / (c * vol)
    f["bb_pctb"] = (ind["bb_pctb"] - 0.5) * 2.0
    f["zscore_20"] = ind["zscore_20"] / 2.0
    f["dist_sma20"] = (c / ind["sma_20"] - 1.0) / (vol * np.sqrt(20))
    f["dist_sma50"] = (c / ind["sma_50"] - 1.0) / (vol * np.sqrt(50))
    f["dist_sma200"] = (c / ind["sma_200"] - 1.0) / (vol * np.sqrt(200))
    f["trend_strength"] = ((ind["sma_20"] - ind["sma_50"]) / c) / (vol * np.sqrt(50))
    f["vol_20"] = np.log(vol / vol.rolling(120, min_periods=20).mean())
    f["atr_pct"] = ind["atr_pct"] * 20.0
    lv = np.log1p(ind["Volume"])
    f["volume_z"] = (lv - lv.rolling(20, min_periods=20).mean()) / lv.rolling(20, min_periods=20).std(ddof=0).replace(0, np.nan)

    f = f[list(MARKET_FEATURES)]
    out = ind.join(f.add_prefix("f_"))
    out = out.iloc[WARMUP:]
    fcols = [f"f_{n}" for n in MARKET_FEATURES]
    out[fcols] = out[fcols].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-CLIP, CLIP)
    # Rule-based strategies need the raw indicators too; they stay in the frame (NaN allowed).
    return out


def feature_columns(view: Optional[Sequence[str]] = None) -> list:
    names = MARKET_FEATURES if view is None else tuple(view)
    unknown = [n for n in names if n not in MARKET_FEATURES]
    if unknown:
        raise ValueError(f"unknown features in view: {unknown}")
    return [f"f_{n}" for n in names]


def observation_dim(view: Optional[Sequence[str]] = None) -> int:
    return len(feature_columns(view)) + len(PORTFOLIO_FEATURES)
