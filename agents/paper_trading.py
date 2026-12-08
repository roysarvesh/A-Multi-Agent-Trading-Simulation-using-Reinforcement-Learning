"""Paper-trading simulator (simulated money only; no broker connectivity).

Runs a policy bar-by-bar over *simulated live* data. The decision at bar t uses only information
through the close of bar t; ``execute`` then fills at the next open via the same TradingEngine used
in backtests (same costs and risk limits).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config import ExecutionConfig, RiskLimits
from environment.trading_engine import ACTION_NAMES, TradingEngine

LABEL = "PAPER TRADING - simulated money, simulated live replay of historical data"


class PaperTradingSession:
    def __init__(self, frame: pd.DataFrame, policy, execution: Optional[ExecutionConfig] = None,
                 limits: Optional[RiskLimits] = None, feature_view=None, start: int = 0):
        self.policy = policy
        self.engine = TradingEngine(frame, execution, limits, None, feature_view)
        self.obs = self.engine.reset(start)
        self.last_signal: Optional[int] = None

    @property
    def finished(self) -> bool:
        return self.engine.done

    def signal(self) -> str:
        """Policy's decision for the current bar (not yet executed)."""
        self.last_signal = int(self.policy.act(self.obs, self.engine))
        return ACTION_NAMES[self.last_signal]

    def execute(self) -> dict:
        if self.last_signal is None:
            self.signal()
        self.obs, reward, done, info = self.engine.step(self.last_signal)
        info = dict(info, action=ACTION_NAMES[self.last_signal], reward=reward, done=done)
        self.last_signal = None
        return info

    def run_to_end(self) -> None:
        while not self.finished:
            self.execute()

    def snapshot(self) -> dict:
        e = self.engine
        px = e._close[e.t]
        return {"date": e._dates[e.t], "price": float(px), "cash": e.cash, "units": e.units,
                "avg_entry": e.avg_entry if e.units > 0 else None,
                "unrealized_pnl": (px - e.avg_entry) * e.units if e.units > 0 else 0.0,
                "realized_pnl": float(sum(t.pnl for t in e.trades)), "equity": e.equity,
                "return_pct": e.equity / e.execution.initial_capital - 1.0, "label": LABEL}
