"""Decision explainability.

Two complementary tools (neither is a causal proof of why a neural policy acts):
* ``indicator_context``  - plain-language reading of the current indicator state.
* ``feature_sensitivity`` - model-agnostic: which observation features, when neutralised or shifted,
  change the model's chosen action at this bar.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from environment.trading_engine import ACTION_NAMES


def indicator_context(row: pd.Series) -> List[str]:
    out = []
    rsi = row.get("rsi")
    if pd.notna(rsi):
        out.append(f"RSI {rsi:.0f}: " + ("oversold (<30)" if rsi < 30 else "overbought (>70)" if rsi > 70 else "neutral"))
    if pd.notna(row.get("macd_hist")):
        out.append("MACD histogram " + ("positive (bullish momentum)" if row["macd_hist"] > 0 else "negative (bearish momentum)"))
    if pd.notna(row.get("sma_20")) and pd.notna(row.get("sma_50")):
        out.append("SMA20 " + ("above" if row["sma_20"] > row["sma_50"] else "below") + " SMA50 (short-term trend " +
                   ("up)" if row["sma_20"] > row["sma_50"] else "down)"))
    if pd.notna(row.get("bb_pctb")):
        b = row["bb_pctb"]
        out.append(f"Bollinger %B {b:.2f}: " + ("below lower band" if b < 0 else "above upper band" if b > 1 else "inside bands"))
    if pd.notna(row.get("zscore_20")):
        out.append(f"20-bar z-score {row['zscore_20']:.2f}")
    if pd.notna(row.get("vol_20")):
        out.append(f"20-bar daily volatility {row['vol_20']:.2%}")
    return out


def feature_sensitivity(predict: Callable[[np.ndarray], int], obs: np.ndarray, names: Sequence[str],
                        shift: float = 1.0) -> pd.DataFrame:
    """For each feature, re-run ``predict`` with it set to 0 and shifted by +/-``shift``.

    Returns the features whose perturbation changes the action, with the resulting actions. An empty
    frame means the decision is locally insensitive to any single feature.
    """
    base = int(predict(obs))
    rows: List[Dict] = []
    for i, n in enumerate(names):
        acts = {}
        for label, val in (("neutral", 0.0), ("+shift", obs[i] + shift), ("-shift", obs[i] - shift)):
            o = obs.copy(); o[i] = val
            acts[label] = int(predict(o))
        changed = [k for k, a in acts.items() if a != base]
        if changed:
            rows.append({"feature": n, "value": float(obs[i]), "base_action": ACTION_NAMES[base],
                         **{k: ACTION_NAMES[a] for k, a in acts.items()}, "n_flips": len(changed)})
    df = pd.DataFrame(rows)
    return df.sort_values("n_flips", ascending=False).reset_index(drop=True) if len(df) else df
