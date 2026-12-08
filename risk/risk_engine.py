"""Risk engine.

Conventions (used consistently across the project):
* **Returns** are simple fractional returns per bar (0.01 == +1%).
* **VaR / CVaR** are reported as *positive loss fractions* of portfolio value
  (VaR=0.02 => "with 95% confidence, a one-bar loss should not exceed 2%").
  Multiply by portfolio value for the monetary figure (``var_amount``).
* Monetary P&L, percentage returns and portfolio value are never mixed in one metric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from config import RiskLimits


# ---------------------------------------------------------------------------
# Distribution-based risk
# ---------------------------------------------------------------------------
def _clean(returns: Sequence[float]) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return r[np.isfinite(r)]


def var_historical(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Historical-simulation VaR as a positive loss fraction (0 if the quantile is a gain)."""
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    q = np.quantile(r, 1.0 - confidence)
    return float(max(-q, 0.0))


def cvar_historical(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Expected shortfall: mean loss over the tail at/below the VaR quantile (>= VaR by construction)."""
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    q = np.quantile(r, 1.0 - confidence)
    tail = r[r <= q]
    return float(max(-tail.mean(), 0.0)) if tail.size else float(max(-q, 0.0))


def var_parametric(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Gaussian VaR (positive loss fraction)."""
    r = _clean(returns)
    if r.size < 2:
        return 0.0
    mu, sd = r.mean(), r.std(ddof=1)
    return float(max(-(mu + stats.norm.ppf(1.0 - confidence) * sd), 0.0))


def portfolio_volatility(returns: Sequence[float], periods_per_year: int = 252, annualize: bool = True) -> float:
    r = _clean(returns)
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    return float(sd * math.sqrt(periods_per_year)) if annualize else float(sd)


def drawdown_series(equity: Sequence[float]) -> np.ndarray:
    """Drawdown as a non-positive fraction of the running peak."""
    e = np.asarray(equity, dtype=float)
    if e.size == 0:
        return e
    peak = np.maximum.accumulate(e)
    return e / peak - 1.0


def max_drawdown(equity: Sequence[float]) -> float:
    """Maximum drawdown as a non-positive fraction (e.g. -0.25)."""
    dd = drawdown_series(equity)
    return float(dd.min()) if dd.size else 0.0


def risk_reward_ratio(trade_pnls: Sequence[float]) -> float:
    """Average winning trade / average losing trade magnitude (inf if no losers, 0 if no winners)."""
    p = _clean(trade_pnls)
    wins, losses = p[p > 0], p[p < 0]
    if wins.size == 0:
        return 0.0
    if losses.size == 0:
        return float("inf")
    return float(wins.mean() / abs(losses.mean()))


def correlation_of_returns(equity_by_agent: Dict[str, Sequence[float]]) -> pd.DataFrame:
    """Correlation of per-bar *returns* (not equity levels, which are spuriously correlated)."""
    rets = {k: pd.Series(np.asarray(v, dtype=float)).pct_change().dropna().reset_index(drop=True)
            for k, v in equity_by_agent.items()}
    n = min(len(v) for v in rets.values())
    return pd.DataFrame({k: v.iloc[:n] for k, v in rets.items()}).corr()


def risk_summary(returns: Sequence[float], equity_last: float, confidence: float = 0.95,
                 periods_per_year: int = 252, equity_curve: Optional[Sequence[float]] = None) -> Dict[str, float]:
    r = _clean(returns)
    var, cvar = var_historical(r, confidence), cvar_historical(r, confidence)
    out = {
        "var_pct": var, "cvar_pct": cvar,
        "var_amount": var * equity_last, "cvar_amount": cvar * equity_last,
        "var_parametric_pct": var_parametric(r, confidence),
        "volatility_annual": portfolio_volatility(r, periods_per_year),
        "confidence": confidence,
    }
    if equity_curve is not None:
        out["max_drawdown"] = max_drawdown(equity_curve)
    return out


# ---------------------------------------------------------------------------
# Position sizing and limit enforcement (used by TradingEngine)
# ---------------------------------------------------------------------------
def buy_notional(equity: float, cash: float, position_value: float, limits: RiskLimits,
                 cost_rate: float) -> float:
    """Maximum cash notional for a BUY order after applying every sizing rule.

    * ``trade_fraction`` : desired order size as a share of equity
    * ``risk_per_trade`` : if a stop-loss is set, size so a stop-out loses <= that share of equity
    * ``max_exposure``   : position value after the trade must stay <= max_exposure * equity
    * cash               : order + commission must be affordable (no leverage / no negative cash)
    """
    if equity <= 0 or cash <= 0:
        return 0.0
    target = limits.trade_fraction * equity
    if limits.risk_per_trade is not None and limits.stop_loss is not None:
        target = min(target, equity * limits.risk_per_trade / limits.stop_loss)
    headroom = limits.max_exposure * equity - position_value
    affordable = cash / (1.0 + cost_rate)
    return float(max(0.0, min(target, headroom, affordable)))


def stop_price(entry: float, limits: RiskLimits) -> Optional[float]:
    return entry * (1.0 - limits.stop_loss) if limits.stop_loss is not None else None


def take_profit_price(entry: float, limits: RiskLimits) -> Optional[float]:
    return entry * (1.0 + limits.take_profit) if limits.take_profit is not None else None


def daily_loss_breached(prev_equity: float, equity: float, limits: RiskLimits) -> bool:
    """True when the bar's equity loss (fraction of the *prior close*) is at/over the limit."""
    if limits.max_daily_loss is None or prev_equity <= 0:
        return False
    return (equity / prev_equity - 1.0) <= -limits.max_daily_loss
