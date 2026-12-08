"""Multi-asset allocation comparison (long-only, fully invested) with out-of-sample evaluation."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from backtesting.performance_metrics import sharpe_ratio
from risk.risk_engine import max_drawdown


def _cov(returns: pd.DataFrame, ridge: float = 1e-6) -> np.ndarray:
    c = returns.cov().to_numpy()
    return c + ridge * np.eye(len(c))


def equal_weight(returns: pd.DataFrame) -> np.ndarray:
    n = returns.shape[1]
    return np.full(n, 1.0 / n)


def inverse_volatility(returns: pd.DataFrame) -> np.ndarray:
    iv = 1.0 / returns.std(ddof=1).to_numpy().clip(min=1e-9)
    return iv / iv.sum()


def _opt(obj, n):
    # Objectives are O(1e-4) for daily returns, below SLSQP's default tolerance: scale up and tighten ftol.
    res = minimize(obj, np.full(n, 1.0 / n), method="SLSQP", bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def min_variance(returns: pd.DataFrame) -> np.ndarray:
    c = _cov(returns)
    return _opt(lambda w: 1e4 * (w @ c @ w), returns.shape[1])


def max_sharpe(returns: pd.DataFrame) -> np.ndarray:
    mu, c = returns.mean().to_numpy(), _cov(returns)
    return _opt(lambda w: -100.0 * (w @ mu) / np.sqrt(w @ c @ w), returns.shape[1])


METHODS = {"Equal weight": equal_weight, "Inverse volatility": inverse_volatility,
           "Minimum variance": min_variance, "Max Sharpe (in-sample fit)": max_sharpe}


def compare_allocations(returns: pd.DataFrame, train_frac: float = 0.6, periods_per_year: int = 252) -> Dict[str, pd.DataFrame]:
    """Fit weights on the first ``train_frac`` of ``returns`` (columns = assets) and evaluate on the rest
    (daily-rebalanced to fixed weights). Returns {"weights": ..., "oos_metrics": ...}."""
    if returns.shape[1] < 2:
        raise ValueError("need at least two assets")
    r = returns.dropna()
    k = int(len(r) * train_frac)
    if k < 60 or len(r) - k < 30:
        raise ValueError("not enough overlapping history to split")
    train, test = r.iloc[:k], r.iloc[k:]
    weights, rows = {}, {}
    for name, fn in METHODS.items():
        w = fn(train)
        weights[name] = w
        pr = test @ w
        eq = (1 + pr).cumprod()
        rows[name] = {"total_return": float(eq.iloc[-1] - 1), "sharpe": sharpe_ratio(pr, 0.0, periods_per_year),
                      "max_drawdown": max_drawdown(np.r_[1.0, eq.to_numpy()]),
                      "ann_vol": float(pr.std(ddof=1) * np.sqrt(periods_per_year))}
    return {"weights": pd.DataFrame(weights, index=r.columns).T, "oos_metrics": pd.DataFrame(rows).T}
