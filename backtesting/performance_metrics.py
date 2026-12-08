"""Performance metrics. Returns are per-bar simple returns; equity is monetary portfolio value."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from risk import risk_engine as rk


def sharpe_ratio(returns: Sequence[float], risk_free_annual: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualised Sharpe: mean(excess)/std(excess, ddof=1) * sqrt(periods)."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return 0.0
    excess = r - risk_free_annual / periods_per_year
    sd = excess.std(ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(excess.mean() / sd * math.sqrt(periods_per_year))


def sortino_ratio(returns: Sequence[float], risk_free_annual: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualised Sortino using target downside deviation sqrt(mean(min(excess,0)^2)) over ALL periods."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return 0.0
    excess = r - risk_free_annual / periods_per_year
    dd = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    if dd < 1e-12:
        return 0.0 if excess.mean() <= 0 else float("inf")
    return float(excess.mean() / dd * math.sqrt(periods_per_year))


def total_return(equity: Sequence[float]) -> float:
    e = np.asarray(equity, float)
    return float(e[-1] / e[0] - 1.0) if e.size >= 2 else 0.0


def cagr(equity: Sequence[float], periods_per_year: int = 252) -> float:
    e = np.asarray(equity, float)
    if e.size < 2 or e[0] <= 0 or e[-1] <= 0:
        return 0.0
    years = (e.size - 1) / periods_per_year
    return float((e[-1] / e[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0


def monthly_returns(equity: pd.Series) -> pd.Series:
    """Calendar-month returns from a dated equity Series."""
    if len(equity) < 2:
        return pd.Series(dtype=float)
    try:
        month_end = equity.resample("ME").last()
    except ValueError:  # pandas < 2.2
        month_end = equity.resample("M").last()
    first = equity.iloc[0]
    prev = month_end.shift(1)
    prev.iloc[0] = first
    return (month_end / prev - 1.0).rename("monthly_return")


def trade_stats(trades: pd.DataFrame) -> Dict[str, float]:
    n = len(trades)
    if n == 0:
        return {"round_trips": 0, "winning_trades": 0, "losing_trades": 0, "win_rate": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0, "risk_reward": 0.0,
                "avg_bars_held": 0.0}
    pnl = trades["pnl"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()
    return {
        "round_trips": int(n), "winning_trades": int(wins.size), "losing_trades": int(losses.size),
        "win_rate": float(wins.size / n),
        "avg_win": float(wins.mean()) if wins.size else 0.0,
        "avg_loss": float(losses.mean()) if losses.size else 0.0,
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "risk_reward": rk.risk_reward_ratio(pnl),
        "avg_bars_held": float(trades["bars_held"].mean()),
    }


def compute_metrics(equity: Sequence[float], trades: pd.DataFrame, n_fills: int, transaction_costs: float,
                    periods_per_year: int = 252, risk_free_annual: float = 0.0,
                    exposure_curve: Optional[Sequence[float]] = None) -> Dict[str, float]:
    e = np.asarray(equity, float)
    r = e[1:] / e[:-1] - 1.0 if e.size > 1 else np.array([])
    out = {
        "initial_capital": float(e[0]), "final_capital": float(e[-1]),
        "total_return": total_return(e), "net_pnl": float(e[-1] - e[0]),
        "cagr": cagr(e, periods_per_year),
        "volatility_annual": rk.portfolio_volatility(r, periods_per_year),
        "sharpe": sharpe_ratio(r, risk_free_annual, periods_per_year),
        "sortino": sortino_ratio(r, risk_free_annual, periods_per_year),
        "max_drawdown": rk.max_drawdown(e),
        "var_95": rk.var_historical(r, 0.95), "cvar_95": rk.cvar_historical(r, 0.95),
        "total_trades": int(n_fills),
        "transaction_costs": float(transaction_costs),
        "avg_exposure": float(np.mean(exposure_curve)) if exposure_curve is not None and len(exposure_curve) else 0.0,
    }
    mdd = out["max_drawdown"]
    out["calmar"] = float(out["cagr"] / abs(mdd)) if mdd < -1e-12 else 0.0
    out.update(trade_stats(trades))
    return out
