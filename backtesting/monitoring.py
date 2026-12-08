"""Model performance monitoring: flag deterioration of a live/paper/backtest return stream."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from backtesting.performance_metrics import sharpe_ratio
from risk.risk_engine import max_drawdown


@dataclass
class MonitorReport:
    baseline_sharpe: float
    recent_sharpe: float
    baseline_max_dd: float
    recent_max_dd: float
    degraded: bool
    reasons: List[str]


def monitor_performance(returns: pd.Series, baseline_bars: int = 250, recent_bars: int = 60,
                        periods_per_year: int = 252, sharpe_drop: float = 1.0, dd_multiple: float = 1.5) -> MonitorReport:
    """Compare the most recent window with the preceding baseline window.

    Flags deterioration when the annualised Sharpe fell by more than ``sharpe_drop`` or the recent
    max drawdown is worse than ``dd_multiple`` x the baseline's (with a 2% floor). This is a statistical
    heuristic with noisy short windows, not proof that a model is broken.
    """
    r = returns.dropna()
    if len(r) < baseline_bars + recent_bars:
        raise ValueError(f"need >= {baseline_bars + recent_bars} returns, got {len(r)}")
    recent = r.iloc[-recent_bars:]
    base = r.iloc[-(baseline_bars + recent_bars):-recent_bars]
    bs, rs = sharpe_ratio(base, 0.0, periods_per_year), sharpe_ratio(recent, 0.0, periods_per_year)
    bd = max_drawdown((1 + base).cumprod()); rd = max_drawdown((1 + recent).cumprod())
    reasons = []
    if bs - rs > sharpe_drop:
        reasons.append(f"Sharpe fell from {bs:.2f} to {rs:.2f}")
    if rd < min(bd, 0.0) * dd_multiple and rd < -0.02:
        reasons.append(f"recent drawdown {rd:.1%} is worse than {dd_multiple}x baseline {bd:.1%}")
    return MonitorReport(bs, rs, bd, rd, bool(reasons), reasons)
