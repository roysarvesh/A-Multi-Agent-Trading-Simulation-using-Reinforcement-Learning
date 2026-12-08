import unittest

import numpy as np
import pandas as pd

from tests.helpers import make_frame, synthetic_df
from backtesting.backtester import (battle_arena, comparison_table, leaderboard, run_backtest, walk_forward,
                                    walk_forward_windows)
from config import AGENT_PROFILES, BENCHMARK_LIMITS, ExecutionConfig, RULE_STRATEGY_LIMITS
from environment.features import build_features
from environment.trading_engine import BUY, HOLD, SELL
from strategies.technical_strategies import STRATEGIES, SignalPolicy


class ConstPolicy:
    def __init__(self, a, name="const"): self.a, self.name = a, name
    def act(self, obs, engine): return self.a


class TestBacktester(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = build_features(synthetic_df(900))
        cls.ex = ExecutionConfig(initial_capital=10_000, commission_bps=5, slippage_bps=5)

    def test_buy_and_hold_matches_analytic_return(self):
        f = make_frame(opens=[100, 100, 105, 110, 120], closes=[100, 102, 107, 115, 125])
        ex = ExecutionConfig(initial_capital=10_000, commission_bps=10, slippage_bps=10)
        res = run_backtest(f, SignalPolicy(pd.Series([1] * 5, index=f.index), "bh"), ex, BENCHMARK_LIMITS, liquidate_at_end=True)
        buy_px = 100 * 1.001
        qty = (10_000 / 1.001) / buy_px
        sell_px = 125 * 0.999
        expected = (10_000 - 10_000 / 1.001 * 1.001) + qty * sell_px * (1 - 0.001)
        # cash after buy = 0 (all in); final = qty*sell_px*(1-commission)
        self.assertAlmostEqual(res.metrics["final_capital"], qty * sell_px * 0.999, places=6)
        self.assertAlmostEqual(res.metrics["total_return"], res.metrics["final_capital"] / 10_000 - 1)
        self.assertEqual(res.metrics["round_trips"], 1)
        self.assertAlmostEqual(res.metrics["transaction_costs"], res.metrics["commission_paid"] + res.metrics["slippage_cost"])
        self.assertAlmostEqual(res.trades.iloc[0]["pnl"], res.metrics["final_capital"] - 10_000, places=6)

    def test_series_alignment_and_dates(self):
        res = run_backtest(self.frame, SignalPolicy(STRATEGIES["MA Crossover"](self.frame), "ma"), self.ex)
        self.assertEqual(len(res.equity), len(self.frame))
        self.assertTrue(res.equity.index.equals(self.frame.index))          # dates preserved, aligned to bars
        self.assertEqual(len(res.returns), len(self.frame) - 1)
        self.assertEqual(len(res.actions), len(self.frame) - 1)
        self.assertIsInstance(res.equity.index, pd.DatetimeIndex)

    def test_no_trade_policy_keeps_capital(self):
        res = run_backtest(self.frame, ConstPolicy(HOLD, "idle"), self.ex)
        self.assertEqual(res.metrics["final_capital"], 10_000)
        self.assertEqual(res.metrics["total_trades"], 0); self.assertEqual(res.metrics["max_drawdown"], 0.0)

    def test_costs_reduce_returns(self):
        sig = STRATEGIES["MACD Crossover"](self.frame)
        free = run_backtest(self.frame, SignalPolicy(sig, "x"), ExecutionConfig(commission_bps=0, slippage_bps=0), RULE_STRATEGY_LIMITS)
        paid = run_backtest(self.frame, SignalPolicy(sig, "x"), ExecutionConfig(commission_bps=20, slippage_bps=20), RULE_STRATEGY_LIMITS)
        self.assertLess(paid.metrics["final_capital"], free.metrics["final_capital"])
        self.assertGreater(paid.metrics["transaction_costs"], 0); self.assertEqual(free.metrics["transaction_costs"], 0)

    def test_every_strategy_runs_with_consistent_metrics(self):
        results = {}
        for name, fn in STRATEGIES.items():
            lim = BENCHMARK_LIMITS if name == "Buy & Hold" else RULE_STRATEGY_LIMITS
            r = run_backtest(self.frame, SignalPolicy(fn(self.frame), name), self.ex, lim)
            m = r.metrics
            self.assertEqual(m["winning_trades"] + m["losing_trades"] + (m["round_trips"] - m["winning_trades"] - m["losing_trades"]), m["round_trips"])
            self.assertLessEqual(m["winning_trades"] + m["losing_trades"], m["round_trips"])
            self.assertLessEqual(m["max_drawdown"], 0.0); self.assertGreaterEqual(m["win_rate"], 0.0); self.assertLessEqual(m["win_rate"], 1.0)
            self.assertTrue(np.isfinite(r.equity).all()); self.assertGreater(r.equity.min(), 0)
            self.assertEqual(m["total_trades"], len(r.fills))
            self.assertAlmostEqual(r.trades["pnl"].sum(), m["final_capital"] - m["initial_capital"], places=5)  # flat at end
            results[name] = r
        table = comparison_table(results)
        self.assertEqual(set(table.index), set(STRATEGIES))
        lb = leaderboard(results, "sharpe")
        self.assertEqual(list(lb["rank"]), list(range(1, len(lb) + 1)))
        self.assertTrue(lb["sharpe"].is_monotonic_decreasing)

    def test_battle_arena_identical_conditions(self):
        entrants = {}
        for name, prof in AGENT_PROFILES.items():     # same scripted policy, different risk profiles
            entrants[name] = {"policy": SignalPolicy(STRATEGIES["Trend Following"](self.frame), name),
                              "limits": prof.limits, "reward": prof.reward}
        res = battle_arena(self.frame, entrants, self.ex)
        idx0 = res["conservative"].equity.index
        for r in res.values():
            self.assertTrue(r.equity.index.equals(idx0))
            self.assertEqual(r.metrics["initial_capital"], 10_000)
        finals = {k: round(v.metrics["final_capital"], 4) for k, v in res.items()}
        self.assertGreater(len(set(finals.values())), 1)  # different risk limits => different outcomes

    def test_walk_forward_windows_are_unseen_and_disjoint(self):
        w = walk_forward_windows(1000, 4, 200)
        self.assertEqual(len(w), 4)
        for (train_end, ts, te), nxt in zip(w, w[1:] + [None]):
            self.assertEqual(train_end, ts)                      # train strictly precedes test
            if nxt: self.assertEqual(te + 1, nxt[1])             # test windows tile with no overlap/gap
        self.assertEqual(w[-1][2], 999)
        with self.assertRaises(ValueError): walk_forward_windows(100, 4, 80)

    def test_walk_forward_runs_and_factory_sees_only_past(self):
        seen = []
        def factory(train, full):
            seen.append((train.index[-1], len(train)))
            return SignalPolicy(STRATEGIES["Trend Following"](full), "tf")
        wf = walk_forward(self.frame, factory, n_windows=3, min_train=300, execution=self.ex, limits=RULE_STRATEGY_LIMITS)
        self.assertEqual(len(wf), 3)
        for (last_train, _), (_, row) in zip(seen, wf.iterrows()):
            self.assertLess(last_train, row["test_start"])
        self.assertTrue((wf["test_start"].iloc[1:].to_numpy() > wf["test_end"].iloc[:-1].to_numpy()).all())

    def test_start_end_subperiod(self):
        res = run_backtest(self.frame, ConstPolicy(BUY, "b"), self.ex, RULE_STRATEGY_LIMITS, start=100, end=300)
        self.assertEqual(res.equity.index[0], self.frame.index[100]); self.assertEqual(res.equity.index[-1], self.frame.index[300])


if __name__ == "__main__":
    unittest.main()


class TestLatestDecision(unittest.TestCase):
    def test_decision_at_last_bar_and_state(self):
        from backtesting.backtester import latest_decision
        f = build_features(synthetic_df(500))
        d = latest_decision(f, ConstPolicy(BUY), ExecutionConfig(), RULE_STRATEGY_LIMITS)
        self.assertEqual(d["date"], f.index[-1]); self.assertEqual(d["action"], "BUY")
        self.assertGreater(d["units"], 0); self.assertAlmostEqual(d["equity"], d["cash"] + d["units"] * d["price"], places=6)
        d2 = latest_decision(f, ConstPolicy(HOLD))
        self.assertEqual(d2["units"], 0); self.assertIsNone(d2["avg_entry"]); self.assertEqual(d2["unrealized_pnl"], 0.0)
