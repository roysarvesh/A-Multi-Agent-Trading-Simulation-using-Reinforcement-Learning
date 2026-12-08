"""Leakage-safe helpers for the LSTM forecaster (numpy/pandas only, unit-tested).

Target at row j  : log return r_j = log(C_j / C_{j-1})
Input for row j  : the previous ``seq_len`` returns  r_{j-seq_len} .. r_{j-1}   (row j is NEVER an input)
Scaling          : mean/std computed on TRAIN targets only.
Splits           : chronological by *target* row; val/test inputs may reach back into earlier splits
                   (that is past information a real forecaster would have) but no target ever does.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class ForecastSplits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def split_targets(n_rows: int, seq_len: int, train_frac: float = 0.7, val_frac: float = 0.15) -> ForecastSplits:
    """Row indices (of the *return* series, where row 0 is NaN) usable as targets for each split."""
    first = seq_len + 1          # row 0 has no return; need seq_len prior returns
    usable = np.arange(first, n_rows)
    if len(usable) < 60:
        raise ValueError(f"not enough rows ({n_rows}) for seq_len={seq_len}")
    i1 = int(len(usable) * train_frac)
    i2 = int(len(usable) * (train_frac + val_frac))
    if i1 < 20 or i2 - i1 < 5 or len(usable) - i2 < 5:
        raise ValueError("series too short to split into train/val/test")
    return ForecastSplits(usable[:i1], usable[i1:i2], usable[i2:])


def make_windows(returns: np.ndarray, targets: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """X[k] = returns[j-seq_len : j], y[k] = returns[j] for j in ``targets``. X shape (N, seq_len, 1)."""
    X = np.stack([returns[j - seq_len:j] for j in targets])[..., None]
    y = returns[targets]
    return X.astype(np.float32), y.astype(np.float32)


def fit_scaler(train_returns: np.ndarray) -> Tuple[float, float]:
    mu, sd = float(np.mean(train_returns)), float(np.std(train_returns))
    return mu, (sd if sd > 1e-12 else 1.0)


def price_metrics(actual: np.ndarray, predicted: np.ndarray, prev_actual: np.ndarray) -> Dict[str, float]:
    """MAE/RMSE in price units, directional accuracy (sign of predicted vs actual move from the previous close)."""
    err = predicted - actual
    true_move, pred_move = actual - prev_actual, predicted - prev_actual
    nz = true_move != 0
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(np.mean(np.abs(err) / actual) * 100),
        "directional_accuracy": float(np.mean(np.sign(pred_move[nz]) == np.sign(true_move[nz]))) if nz.any() else float("nan"),
        "n": int(len(actual)),
    }


def naive_baseline(actual: np.ndarray, prev_actual: np.ndarray) -> Dict[str, float]:
    """Random-walk baseline: predict tomorrow's price = today's price. Any model must beat this to be useful."""
    err = prev_actual - actual
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


def residual_interval(val_residuals: np.ndarray, level: float = 0.8) -> Tuple[float, float]:
    """Empirical (lo, hi) quantiles of 1-step return residuals measured on the VALIDATION split."""
    a = (1 - level) / 2
    return float(np.quantile(val_residuals, a)), float(np.quantile(val_residuals, 1 - a))


def horizon_interval(last_price: float, mean_returns: np.ndarray, lo_q: float, hi_q: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Price path + approximate band: 1-step residual quantiles scaled by sqrt(h) (random-walk error growth).
    This is an approximation, not a calibrated predictive distribution."""
    h = np.arange(1, len(mean_returns) + 1)
    cum = np.cumsum(mean_returns)
    mid = last_price * np.exp(cum)
    lo = last_price * np.exp(cum + lo_q * np.sqrt(h))
    hi = last_price * np.exp(cum + hi_q * np.sqrt(h))
    return mid, lo, hi
