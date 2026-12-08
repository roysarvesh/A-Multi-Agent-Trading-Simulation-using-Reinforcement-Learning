"""Shared test helpers."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from environment.features import MARKET_FEATURES


def make_frame(opens, highs=None, lows=None, closes=None, start="2022-01-03", freq="B"):
    """Hand-built OHLC frame with neutral (zero) feature columns."""
    opens = np.asarray(opens, float)
    closes = np.asarray(closes if closes is not None else opens, float)
    highs = np.asarray(highs if highs is not None else np.maximum(opens, closes), float)
    lows = np.asarray(lows if lows is not None else np.minimum(opens, closes), float)
    idx = pd.date_range(start, periods=len(opens), freq=freq)
    df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": 1e6}, index=idx)
    for n in MARKET_FEATURES:
        df[f"f_{n}"] = 0.0
    return df


def synthetic_df(n_days=900, seed=7, symbol="TEST"):
    from data.market_data import SyntheticProvider
    return SyntheticProvider(seed=seed).fetch(symbol, "2019-01-01", (pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(n_days * 1.45))).date())
