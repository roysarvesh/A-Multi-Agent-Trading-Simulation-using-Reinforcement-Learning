"""Backtester: runs any policy through ``TradingEngine`` under identical conditions."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Protocol

import numpy as np
import pandas as pd

from backtesting.performance_metrics import compute_metrics, monthly_returns
from config import ExecutionConfig, RewardConfig, RiskLimits
from environment.trading_engine import ACTION_NAMES, TradingEngine

log = logging.getLogger(__name__)


class Policy(Protocol):
    name: str

    def act(self, obs: np.ndarray, engine: TradingEngine) -> int: ...


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series                 # dated portfolio value (monetary)
    returns: pd.Series                # per-bar simple returns
    exposure: pd.Series
    actions: pd.Series                # policy decisions per bar (0/1/2)
    trades: pd.DataFrame              # completed round trips
    fills: pd.DataFrame               # every executed order
    metrics: Dict[str, float]
    rejections: List[tuple] = field(default_factory=list)

    def monthly(self) -> pd.Series:
        return monthly_returns(self.equity)


def run_backtest(frame: pd.DataFrame, policy: Policy, execution: Optional[ExecutionConfig] = None,
                 limits: Optional[RiskLimits] = None, reward: Optional[RewardConfig] = None,
                 feature_view=None, periods_per_year: int = 252, liquidate_at_end: bool = True,
                 start: int = 0, end: Optional[int] = None) -> BacktestResult:
    """Run ``policy`` over ``frame`` (a feature frame from ``build_features``).

    The policy only ever receives the observation at the close of bar t and the engine
    (state up to bar t); fills occur at bar t+1's open. ``liquidate_at_end`` sells any open
    position at the final close (with costs) so final capital is fully realised cash.
    """
    execution = execution or ExecutionConfig()
    eng = TradingEngine(frame, execution, limits, reward, feature_view)
    obs = eng.reset(start, end)
    while not eng.done:
        action = policy.act(obs, eng)
        obs, _, _, _ = eng.step(action)
    if liquidate_at_end:
        eng.liquidate()
    idx = pd.DatetimeIndex(eng.dates)
    equity = pd.Series(eng.equity_curve, index=idx, name=policy.name)
    returns = equity.pct_change().dropna()
    n_fills = len(eng.fills)
    metrics = compute_metrics(eng.equity_curve, eng.trades_frame(), n_fills, eng.transaction_costs,
                              periods_per_year, execution.risk_free_rate, eng.exposure_curve)
    metrics["commission_paid"] = eng.total_commission
    metrics["slippage_cost"] = eng.total_slippage
    metrics["rejected_orders"] = len(eng.rejections)
    return BacktestResult(
        name=policy.name, equity=equity, returns=returns,
        exposure=pd.Series(eng.exposure_curve, index=idx),
        actions=pd.Series(eng.actions_taken, index=idx[1:]),
        trades=eng.trades_frame(), fills=eng.fills_frame(), metrics=metrics, rejections=list(eng.rejections))


def battle_arena(frame: pd.DataFrame, entrants: Dict[str, dict], execution: Optional[ExecutionConfig] = None,
                 periods_per_year: int = 252, start: int = 0, end: Optional[int] = None) -> Dict[str, BacktestResult]:
    """Run several entrants on the SAME frame, capital, cost model and period.

    ``entrants[name] = {"policy": Policy, "limits": RiskLimits, "reward": RewardConfig, "feature_view": ...}``
    Each entrant keeps its own risk profile; everything else is identical.
    """
    results = {}
    for name, spec in entrants.items():
        try:
            results[name] = run_backtest(frame, spec["policy"], execution, spec.get("limits"), spec.get("reward"),
                                         spec.get("feature_view"), periods_per_year, start=start, end=end)
        except Exception:
            log.exception("entrant %s failed", name)
            raise
    return results


def comparison_table(results: Dict[str, BacktestResult]) -> pd.DataFrame:
    cols = ["initial_capital", "final_capital", "total_return", "win_rate", "sharpe", "sortino", "max_drawdown",
            "total_trades", "winning_trades", "losing_trades", "transaction_costs", "round_trips"]
    return pd.DataFrame({k: {c: r.metrics.get(c, np.nan) for c in cols} for k, r in results.items()}).T


def leaderboard(results: Dict[str, BacktestResult], rank_by: str = "sharpe") -> pd.DataFrame:
    t = comparison_table(results)
    t = t.sort_values(rank_by, ascending=False)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def walk_forward_windows(n: int, n_windows: int = 4, min_train: int = 200) -> List[tuple]:
    """Expanding-window folds: (train_end, test_start, test_end) index triples over ``n`` rows.

    Test windows are consecutive, equally sized, non-overlapping and strictly after their training data.
    """
    if n_windows < 1:
        raise ValueError("n_windows >= 1")
    test_len = (n - min_train) // n_windows
    if test_len < 20:
        raise ValueError(f"series too short ({n} rows) for {n_windows} walk-forward windows")
    out = []
    for k in range(n_windows):
        ts = min_train + k * test_len
        te = n if k == n_windows - 1 else ts + test_len
        out.append((ts, ts, te - 1))
    return out


def walk_forward(frame: pd.DataFrame, policy_factory, n_windows: int = 4, min_train: int = 200,
                 execution: Optional[ExecutionConfig] = None, limits: Optional[RiskLimits] = None,
                 feature_view=None, periods_per_year: int = 252) -> pd.DataFrame:
    """Evaluate on consecutive unseen windows.

    ``policy_factory(train_frame, full_frame) -> Policy`` is called once per fold. Anything that is
    *fitted* (RL training, thresholds) must use ``train_frame`` only - it holds just the rows before the
    test window. ``full_frame`` is for building causal signals indexed by bar (indicator signals at
    row t only use rows <= t). Returns one row of metrics per fold.
    """
    rows = []
    for k, (train_end, ts, te) in enumerate(walk_forward_windows(len(frame), n_windows, min_train)):
        policy = policy_factory(frame.iloc[:train_end], frame)
        res = run_backtest(frame, policy, execution, limits, None, feature_view, periods_per_year, start=ts, end=te)
        row = {"fold": k + 1, "test_start": frame.index[ts], "test_end": frame.index[te]}
        row.update({m: res.metrics[m] for m in ("total_return", "sharpe", "sortino", "max_drawdown", "total_trades", "win_rate")})
        rows.append(row)
    return pd.DataFrame(rows)


def latest_decision(frame: pd.DataFrame, policy: Policy, execution: Optional[ExecutionConfig] = None,
                    limits: Optional[RiskLimits] = None, reward: Optional[RewardConfig] = None,
                    feature_view=None) -> dict:
    """Replay ``frame`` and return the policy's decision at the LAST bar (to be executed at the next open),
    together with the simulated portfolio state. Uses only information up to the last close."""
    eng = TradingEngine(frame, execution or ExecutionConfig(), limits, reward, feature_view)
    obs = eng.reset()
    while not eng.done:
        obs, _, _, _ = eng.step(policy.act(obs, eng))
    action = int(policy.act(obs, eng))
    px = float(eng._close[eng.t])
    return {"action": ACTION_NAMES[action], "action_id": action, "obs": obs, "date": eng._dates[eng.t], "price": px,
            "cash": eng.cash, "units": eng.units, "avg_entry": eng.avg_entry if eng.units > 0 else None,
            "unrealized_pnl": (px - eng.avg_entry) * eng.units if eng.units > 0 else 0.0,
            "equity": eng.equity, "halted": eng.halt_buys, "feature_names": [c[2:] for c in eng.feature_cols]}
