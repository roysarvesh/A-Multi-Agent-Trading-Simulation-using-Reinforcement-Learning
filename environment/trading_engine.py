"""Pure-numpy single-asset, long-only paper-trading engine.

This is the single source of truth for portfolio accounting, transaction costs, slippage, risk
limits and the reward signal. The Gymnasium/PettingZoo wrappers, the backtester, the rule-based
strategies and the paper-trading simulator all run *this* engine, so every agent is evaluated
under identical conditions.

Timing (no look-ahead)
----------------------
At step ``t`` the agent observes features computed from data up to and including the **close of
bar t**. The chosen action is executed at the **open of bar t+1** (plus adverse slippage and
commission). Stop-loss / take-profit are checked against bar t+1's open/low/high. The portfolio
is then marked to the close of bar t+1 and the reward is computed.

Risk limits (``RiskLimits``) are enforced here:
* position size (trade_fraction, risk_per_trade vs stop distance, max_exposure, available cash)
* stop-loss and take-profit (gap-aware; stop wins if both are touched in one bar)
* maximum daily loss: after a bar whose equity loss exceeds the limit, new BUYs are blocked
  for the next bar (SELLs and protective exits are always allowed)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from config import ExecutionConfig, RewardConfig, RiskLimits
from environment.features import PORTFOLIO_FEATURES, feature_columns
from risk import risk_engine as rk

HOLD, BUY, SELL = 0, 1, 2
ACTION_NAMES = {HOLD: "HOLD", BUY: "BUY", SELL: "SELL"}


@dataclass
class Fill:
    bar: int
    date: pd.Timestamp
    side: str
    qty: float
    price: float            # executed price (after slippage)
    ref_price: float        # price before slippage
    notional: float
    commission: float
    slippage_cost: float
    reason: str             # signal | stop_loss | take_profit | end_of_data


@dataclass
class Trade:
    """A completed round trip (flat -> long -> flat)."""
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    qty: float
    entry_price: float      # average executed entry price
    exit_price: float
    pnl: float              # monetary P&L net of commissions (slippage is inside the prices)
    return_pct: float       # pnl / capital committed (cost basis incl. commissions)
    bars_held: int
    exit_reason: str


class TradingEngine:
    def __init__(self, frame: pd.DataFrame, execution: Optional[ExecutionConfig] = None,
                 limits: Optional[RiskLimits] = None, reward: Optional[RewardConfig] = None,
                 feature_view: Optional[Sequence[str]] = None):
        for col in ("Open", "High", "Low", "Close"):
            if col not in frame.columns:
                raise ValueError(f"frame missing column {col}")
        if len(frame) < 3:
            raise ValueError("frame needs at least 3 bars")
        self.frame = frame
        self.execution = execution or ExecutionConfig()
        self.limits = limits or RiskLimits()
        self.reward_cfg = reward or RewardConfig()
        self.feature_cols = feature_columns(feature_view)
        missing = [c for c in self.feature_cols if c not in frame.columns]
        if missing:
            raise ValueError(f"frame missing feature columns (run build_features first): {missing[:3]}...")
        self._open = frame["Open"].to_numpy(float)
        self._high = frame["High"].to_numpy(float)
        self._low = frame["Low"].to_numpy(float)
        self._close = frame["Close"].to_numpy(float)
        self._feat = frame[self.feature_cols].to_numpy(np.float32)
        self._dates = frame.index
        self.n = len(frame)
        self.obs_dim = len(self.feature_cols) + len(PORTFOLIO_FEATURES)
        self._comm = self.execution.commission_bps / 1e4
        self._slip = self.execution.slippage_bps / 1e4
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, start: int = 0, end: Optional[int] = None) -> np.ndarray:
        end = self.n - 1 if end is None else end
        if not (0 <= start < end <= self.n - 1):
            raise ValueError(f"invalid episode bounds start={start} end={end} n={self.n}")
        self.start, self.end, self.t = start, end, start
        cap = self.execution.initial_capital
        self.cash = cap
        self.units = 0.0
        self.avg_entry = 0.0
        self.cost_basis = 0.0      # cash spent on the open position incl. commissions
        self.entry_date = None
        self.bars_held = 0
        self.halt_buys = False
        self.peak = cap
        self.equity = cap
        self.fills: List[Fill] = []
        self.trades: List[Trade] = []
        self.rejections: List[tuple] = []
        self.total_commission = 0.0
        self.total_slippage = 0.0
        self.equity_curve = [cap]
        self.dates = [self._dates[start]]
        self.exposure_curve = [0.0]
        self.actions_taken: List[int] = []
        self.done = False
        return self._obs()

    @property
    def transaction_costs(self) -> float:
        return self.total_commission + self.total_slippage

    @property
    def position_value(self) -> float:
        return self.units * self._close[self.t]

    def _mark(self, i: int) -> float:
        return self.cash + self.units * self._close[i]

    # ------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        i = self.t
        eq = max(self._mark(i), 1e-9)
        close = self._close[i]
        in_pos = self.units > 0
        unreal = (close / self.avg_entry - 1.0) / 0.10 if in_pos else 0.0
        dd = 1.0 - eq / self.peak if self.peak > 0 else 0.0
        port = np.array([
            self.cash / eq,
            self.units * close / eq,
            np.clip(unreal, -5, 5),
            min(self.bars_held, 100) / 50.0,
            np.clip(dd * 5.0, 0, 5),
            1.0 if in_pos else 0.0,
        ], dtype=np.float32)
        return np.concatenate([self._feat[i], port]).astype(np.float32)

    # --------------------------------------------------------------- execution
    def _buy(self, i: int, ref_price: float, reason: str) -> Optional[Fill]:
        equity = self.cash + self.units * ref_price
        notional = rk.buy_notional(equity, self.cash, self.units * ref_price, self.limits, self._comm)
        price = ref_price * (1.0 + self._slip)
        qty = notional / price
        if not self.execution.allow_fractional:
            qty = math.floor(qty)
        notional = qty * price
        if notional < self.execution.min_trade_notional or qty <= 0:
            self.rejections.append((self._dates[i], "BUY", "size below minimum / no capacity"))
            return None
        commission = notional * self._comm
        self.cash -= notional + commission
        new_units = self.units + qty
        self.avg_entry = (self.avg_entry * self.units + price * qty) / new_units
        self.cost_basis += notional + commission
        if self.units == 0:
            self.entry_date = self._dates[i]
            self.bars_held = 0
        self.units = new_units
        slip_cost = (price - ref_price) * qty
        return self._record(i, "BUY", qty, price, ref_price, notional, commission, slip_cost, reason)

    def _sell_all(self, i: int, ref_price: float, reason: str) -> Optional[Fill]:
        if self.units <= 0:
            return None
        qty = self.units
        price = ref_price * (1.0 - self._slip)
        notional = qty * price
        commission = notional * self._comm
        self.cash += notional - commission
        pnl = notional - commission - self.cost_basis
        self.trades.append(Trade(self.entry_date, self._dates[i], qty, self.avg_entry, price, pnl,
                                 pnl / self.cost_basis if self.cost_basis > 0 else 0.0, self.bars_held, reason))
        slip_cost = (ref_price - price) * qty
        self.units, self.avg_entry, self.cost_basis, self.entry_date, self.bars_held = 0.0, 0.0, 0.0, None, 0
        return self._record(i, "SELL", qty, price, ref_price, notional, commission, slip_cost, reason)

    def _record(self, i, side, qty, price, ref, notional, commission, slip_cost, reason) -> Fill:
        f = Fill(i, self._dates[i], side, qty, price, ref, notional, commission, slip_cost, reason)
        self.fills.append(f)
        self.total_commission += commission
        self.total_slippage += slip_cost
        return f

    # -------------------------------------------------------------------- step
    def step(self, action: int):
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        action = int(action)
        if action not in (HOLD, BUY, SELL):
            raise ValueError(f"invalid action {action}")
        nxt = self.t + 1
        o, h, l, c = self._open[nxt], self._high[nxt], self._low[nxt], self._close[nxt]
        equity_prev = self.equity
        costs_before = self.transaction_costs
        step_fills: List[Fill] = []
        note = ""
        lim = self.limits

        sl = rk.stop_price(self.avg_entry, lim) if self.units > 0 else None
        tp = rk.take_profit_price(self.avg_entry, lim) if self.units > 0 else None
        protective_exit = False

        # (1) gap through stop / target at the open
        if self.units > 0:
            if sl is not None and o <= sl:
                step_fills.append(self._sell_all(nxt, o, "stop_loss")); protective_exit = True
            elif tp is not None and o >= tp:
                step_fills.append(self._sell_all(nxt, o, "take_profit")); protective_exit = True

        # (2) agent action at the open
        if protective_exit:
            note = "action ignored: protective exit this bar"
        elif action == BUY:
            if self.halt_buys:
                self.rejections.append((self._dates[nxt], "BUY", "blocked: max daily loss limit"))
                note = "BUY blocked by max daily loss limit"
            else:
                f = self._buy(nxt, o, "signal")
                if f:
                    step_fills.append(f)
                else:
                    note = "BUY rejected (size/exposure limits)"
        elif action == SELL and self.units > 0:
            step_fills.append(self._sell_all(nxt, o, "signal"))

        # (3) intrabar stop / target (stop is checked first: conservative when both touched)
        if self.units > 0 and not protective_exit:
            sl = rk.stop_price(self.avg_entry, lim)
            tp = rk.take_profit_price(self.avg_entry, lim)
            if sl is not None and l <= sl:
                step_fills.append(self._sell_all(nxt, sl, "stop_loss"))
            elif tp is not None and h >= tp:
                step_fills.append(self._sell_all(nxt, tp, "take_profit"))

        # (4) mark to close, reward, daily-loss flag
        if self.units > 0:
            self.bars_held += 1
        self.t = nxt
        self.equity = self._mark(nxt)
        ret = self.equity / equity_prev - 1.0
        dd_prev = 1.0 - equity_prev / self.peak
        self.peak = max(self.peak, self.equity)
        dd_now = 1.0 - self.equity / self.peak
        self.halt_buys = rk.daily_loss_breached(equity_prev, self.equity, lim)

        rc = self.reward_cfg
        reward = rc.scale * (ret - rc.risk_aversion * ret * ret
                             - rc.downside_weight * min(ret, 0.0) ** 2
                             - rc.drawdown_penalty * max(0.0, dd_now - dd_prev))

        self.equity_curve.append(self.equity)
        self.dates.append(self._dates[nxt])
        self.exposure_curve.append(self.units * c / self.equity if self.equity > 0 else 0.0)
        self.actions_taken.append(action)
        self.done = self.t >= self.end or self.equity <= 0
        info = {
            "date": self._dates[nxt], "equity": self.equity, "return": ret, "cash": self.cash,
            "units": self.units, "price": c, "fills": step_fills, "note": note,
            "cost_step": self.transaction_costs - costs_before, "drawdown": -dd_now,
            "halted": self.halt_buys,
        }
        return self._obs(), float(reward), self.done, info

    # --------------------------------------------------------------- utilities
    def liquidate(self) -> Optional[Fill]:
        """Sell any open position at the current bar's close (with slippage + commission)."""
        if self.units <= 0:
            return None
        f = self._sell_all(self.t, self._close[self.t], "end_of_data")
        self.equity = self._mark(self.t)
        self.equity_curve[-1] = self.equity
        self.exposure_curve[-1] = 0.0
        return f

    def returns(self) -> np.ndarray:
        e = np.asarray(self.equity_curve, float)
        return e[1:] / e[:-1] - 1.0

    def trades_frame(self) -> pd.DataFrame:
        cols = ["entry_date", "exit_date", "qty", "entry_price", "exit_price", "pnl", "return_pct", "bars_held", "exit_reason"]
        if not self.trades:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([t.__dict__ for t in self.trades])[cols]

    def fills_frame(self) -> pd.DataFrame:
        cols = ["bar", "date", "side", "qty", "price", "ref_price", "notional", "commission", "slippage_cost", "reason"]
        if not self.fills:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([f.__dict__ for f in self.fills])[cols]
