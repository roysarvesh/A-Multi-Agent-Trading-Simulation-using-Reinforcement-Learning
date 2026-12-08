import unittest

import numpy as np

from tests.helpers import make_frame, synthetic_df
from config import ExecutionConfig, RewardConfig, RiskLimits
from environment.features import build_features, observation_dim, MARKET_FEATURES
from environment.trading_engine import BUY, HOLD, SELL, TradingEngine

NO_RISK = RiskLimits(max_exposure=1.0, trade_fraction=0.5, risk_per_trade=None, stop_loss=None,
                     take_profit=None, max_daily_loss=None)
COSTS = ExecutionConfig(initial_capital=10_000, commission_bps=10, slippage_bps=10)
FREE = ExecutionConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)


class TestAccounting(unittest.TestCase):
    def test_buy_fills_at_next_open_with_costs(self):
        f = make_frame(opens=[100, 100, 110, 120], closes=[100, 102, 111, 125])
        e = TradingEngine(f, COSTS, NO_RISK)
        e.reset()
        obs, r, done, info = e.step(BUY)
        fill = info["fills"][0]
        self.assertEqual(fill.bar, 1)                                    # executed on bar t+1, not bar t
        self.assertAlmostEqual(fill.ref_price, 100.0)                    # next open
        self.assertAlmostEqual(fill.price, 100.0 * 1.001)                # adverse slippage
        self.assertAlmostEqual(fill.notional, 5000.0)                    # 50% of equity
        self.assertAlmostEqual(fill.commission, 5.0)
        self.assertAlmostEqual(e.cash, 10_000 - 5000 - 5)
        qty = 5000 / 100.1
        self.assertAlmostEqual(e.units, qty)
        self.assertAlmostEqual(e.equity, e.cash + qty * 102)             # marked at bar-1 close
        self.assertAlmostEqual(fill.slippage_cost, 0.1 * qty)

    def test_equity_identity_every_step(self):
        df = build_features(synthetic_df(500))
        e = TradingEngine(df, COSTS, RiskLimits(max_exposure=0.8, trade_fraction=0.3))
        rng = np.random.default_rng(0)
        e.reset()
        while not e.done:
            _, _, _, info = e.step(int(rng.integers(0, 3)))
            self.assertAlmostEqual(e.equity, e.cash + e.units * info["price"], places=6)
            self.assertGreaterEqual(e.cash, -1e-9)                      # never negative cash (no leverage)
            self.assertGreaterEqual(e.units, 0.0)                       # long only
            self.assertLessEqual(e.units * info["price"] / e.equity, 1.0 + 1e-9)

    def test_round_trip_pnl_matches_cash_delta(self):
        f = make_frame(opens=[100, 100, 110, 120, 120], closes=[100, 105, 115, 120, 120])
        e = TradingEngine(f, COSTS, NO_RISK); e.reset()
        e.step(BUY)                      # buy at open1=100 (+slip)
        e.step(HOLD)
        _, _, _, info = e.step(SELL)     # sell at open3=120 (-slip)
        e.liquidate()
        self.assertEqual(len(e.trades), 1)
        tr = e.trades[0]
        self.assertAlmostEqual(tr.pnl, e.cash - 10_000, places=8)       # P&L equals change in cash when flat
        self.assertGreater(tr.pnl, 0)
        self.assertAlmostEqual(tr.entry_price, 100.1); self.assertAlmostEqual(tr.exit_price, 120 * 0.999)
        self.assertEqual(tr.exit_reason, "signal")
        self.assertAlmostEqual(e.transaction_costs, e.total_commission + e.total_slippage)

    def test_sell_without_position_is_noop_and_buy_cash_limit(self):
        f = make_frame(opens=[100] * 6, closes=[100] * 6)
        e = TradingEngine(f, FREE, RiskLimits(max_exposure=1.0, trade_fraction=1.0, risk_per_trade=None, stop_loss=None)); e.reset()
        _, _, _, info = e.step(SELL)
        self.assertEqual(info["fills"], [])
        e.step(BUY); e.step(BUY)         # second buy has nothing left to spend
        self.assertAlmostEqual(e.cash, 0.0, places=6)
        self.assertAlmostEqual(e.units, 100.0)
        self.assertGreaterEqual(len(e.rejections), 1)

    def test_whole_shares_when_not_fractional(self):
        f = make_frame(opens=[333] * 5, closes=[333] * 5)
        cfg = ExecutionConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0, allow_fractional=False)
        e = TradingEngine(f, cfg, RiskLimits(trade_fraction=1.0, risk_per_trade=None, stop_loss=None)); e.reset()
        e.step(BUY)
        self.assertEqual(e.units, 30.0)

    def test_invalid_inputs(self):
        f = make_frame([100] * 5)
        with self.assertRaises(ValueError): TradingEngine(f.drop(columns=["Open"]))
        with self.assertRaises(ValueError): TradingEngine(f.drop(columns=["f_rsi"]))
        e = TradingEngine(f); e.reset()
        with self.assertRaises(ValueError): e.step(7)
        while not e.done: e.step(HOLD)
        with self.assertRaises(RuntimeError): e.step(HOLD)
        with self.assertRaises(ValueError): e.reset(start=3, end=2)


class TestRiskEnforcement(unittest.TestCase):
    def _engine(self, opens, highs, lows, closes, limits):
        return TradingEngine(make_frame(opens, highs, lows, closes), FREE, limits)

    def test_stop_loss_intrabar_fills_at_stop(self):
        lim = RiskLimits(max_exposure=1, trade_fraction=0.5, risk_per_trade=None, stop_loss=0.05, take_profit=None, max_daily_loss=None)
        e = self._engine([100, 100, 100, 100], [100, 101, 101, 101], [100, 99, 90, 99], [100, 100, 92, 95], lim); e.reset()
        e.step(BUY)                                  # fills 100 on bar1
        _, _, _, info = e.step(HOLD)                 # bar2 low 90 <= stop 95 => exit at 95
        f = info["fills"][0]
        self.assertEqual(f.reason, "stop_loss"); self.assertAlmostEqual(f.price, 95.0)
        self.assertEqual(e.units, 0)
        self.assertAlmostEqual(e.trades[0].return_pct, -0.05, places=9)

    def test_stop_loss_gap_fills_at_open_not_stop(self):
        lim = RiskLimits(max_exposure=1, trade_fraction=0.5, risk_per_trade=None, stop_loss=0.05, take_profit=None, max_daily_loss=None)
        e = self._engine([100, 100, 80, 80], [100, 100, 82, 82], [100, 100, 79, 79], [100, 100, 81, 81], lim); e.reset()
        e.step(BUY)
        _, _, _, info = e.step(HOLD)
        self.assertAlmostEqual(info["fills"][0].price, 80.0)            # gap: worse than stop price

    def test_take_profit_and_stop_priority(self):
        lim = RiskLimits(max_exposure=1, trade_fraction=0.5, risk_per_trade=None, stop_loss=0.05, take_profit=0.10, max_daily_loss=None)
        e = self._engine([100, 100, 100], [100, 100, 111], [100, 100, 99], [100, 100, 108], lim); e.reset()
        e.step(BUY)
        _, _, _, info = e.step(HOLD)
        self.assertEqual(info["fills"][0].reason, "take_profit"); self.assertAlmostEqual(info["fills"][0].price, 110.0)
        # both touched in one bar -> stop wins (conservative)
        e2 = self._engine([100, 100, 100], [100, 100, 115], [100, 100, 90], [100, 100, 100], lim); e2.reset()
        e2.step(BUY); _, _, _, i2 = e2.step(HOLD)
        self.assertEqual(i2["fills"][0].reason, "stop_loss")

    def test_max_exposure_enforced(self):
        lim = RiskLimits(max_exposure=0.3, trade_fraction=1.0, risk_per_trade=None, stop_loss=None, take_profit=None, max_daily_loss=None)
        e = self._engine([100] * 8, None, None, [100] * 8, lim); e.reset()
        for _ in range(6): e.step(BUY)
        self.assertLessEqual(e.units * 100 / e.equity, 0.3 + 1e-9)
        self.assertAlmostEqual(e.units * 100 / e.equity, 0.3, places=6)

    def test_risk_per_trade_position_sizing(self):
        lim = RiskLimits(max_exposure=1, trade_fraction=1.0, risk_per_trade=0.01, stop_loss=0.05, take_profit=None, max_daily_loss=None)
        e = self._engine([100] * 5, None, None, [100] * 5, lim); e.reset()
        _, _, _, info = e.step(BUY)
        self.assertAlmostEqual(info["fills"][0].notional, 2000.0)       # 1% of 10k at risk / 5% stop
        # a stop-out then loses ~1% of equity
        e2 = self._engine([100, 100, 90, 90], [100, 100, 90, 90], [100, 100, 90, 90], [100, 100, 90, 90], lim); e2.reset()
        e2.step(BUY); e2.step(HOLD)
        self.assertAlmostEqual(e2.equity, 10_000 - 2000 * 0.10, places=6)  # gap to 90 (10% < 5% stop => worse) documents gap risk

    def test_daily_loss_blocks_next_buy_but_not_sell(self):
        lim = RiskLimits(max_exposure=1, trade_fraction=0.9, risk_per_trade=None, stop_loss=None, take_profit=None, max_daily_loss=0.02)
        opens  = [100, 100, 90, 90, 90, 90]
        closes = [100, 100, 90, 90, 90, 90]
        e = self._engine(opens, None, None, closes, lim); e.reset()
        e.step(BUY)                      # buy 100 on bar1
        _, _, _, info = e.step(HOLD)     # bar2: -10% on 90% invested => ~-9% > 2% limit
        self.assertTrue(info["halted"])
        units_before = e.units
        _, _, _, info = e.step(BUY)      # blocked
        self.assertEqual(e.units, units_before)
        self.assertIn("daily loss", info["note"])
        self.assertFalse(info["halted"])  # flat bar afterwards -> halt lifts
        _, _, _, info = e.step(BUY)
        self.assertGreater(e.units, units_before)

    def test_sell_always_allowed_when_halted(self):
        lim = RiskLimits(max_exposure=1, trade_fraction=0.9, risk_per_trade=None, stop_loss=None, take_profit=None, max_daily_loss=0.02)
        e = self._engine([100, 100, 90, 90, 90], None, None, [100, 100, 90, 90, 90], lim); e.reset()
        e.step(BUY); e.step(HOLD)
        _, _, _, info = e.step(SELL)
        self.assertEqual(e.units, 0)


class TestRewardAndObservation(unittest.TestCase):
    def test_flat_and_idle_agent_gets_zero_reward(self):
        f = make_frame(np.linspace(100, 150, 30))
        e = TradingEngine(f, COSTS, NO_RISK); e.reset()
        rewards = [e.step(HOLD)[1] for _ in range(10)]
        self.assertEqual(rewards, [0.0] * 10)

    def test_trading_in_flat_market_is_penalised_by_costs(self):
        f = make_frame([100] * 20)
        e = TradingEngine(f, COSTS, NO_RISK); e.reset()
        r_buy = e.step(BUY)[1]
        r_sell = e.step(SELL)[1]
        self.assertLess(r_buy, 0); self.assertLess(r_sell, 0)           # buying/selling is never rewarded by itself

    def test_reward_follows_pnl_sign_and_risk_penalty_lowers_it(self):
        f = make_frame(opens=[100, 100, 100, 100], closes=[100, 100, 110, 100])
        mild = TradingEngine(f, FREE, NO_RISK, RewardConfig(risk_aversion=0.0, scale=1.0)); mild.reset()
        strict = TradingEngine(f, FREE, NO_RISK, RewardConfig(risk_aversion=20.0, downside_weight=40.0, scale=1.0)); strict.reset()
        for en in (mild, strict): en.step(BUY)
        r_up_mild, r_up_strict = mild.step(HOLD)[1], strict.step(HOLD)[1]
        self.assertGreater(r_up_mild, 0); self.assertLess(r_up_strict, r_up_mild)
        r_dn_mild, r_dn_strict = mild.step(HOLD)[1], strict.step(HOLD)[1]
        self.assertLess(r_dn_mild, 0); self.assertLess(r_dn_strict, r_dn_mild)

    def test_reward_equals_scaled_return_when_unpenalised(self):
        f = make_frame(opens=[100, 100, 100], closes=[100, 100, 104])
        e = TradingEngine(f, FREE, NO_RISK, RewardConfig(risk_aversion=0.0, scale=100.0)); e.reset()
        e.step(BUY)
        _, r, _, info = e.step(HOLD)
        self.assertAlmostEqual(r, 100.0 * info["return"])
        self.assertAlmostEqual(info["return"], 0.5 * 0.04)

    def test_observation_shape_bounds_and_view(self):
        df = build_features(synthetic_df(400))
        e = TradingEngine(df); obs = e.reset()
        self.assertEqual(obs.shape, (observation_dim(),)); self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all()); self.assertLessEqual(np.abs(obs).max(), 5.0 + 1e-6)
        view = ("rsi", "bb_pctb")
        e2 = TradingEngine(df, feature_view=view)
        self.assertEqual(e2.reset().shape, (observation_dim(view),))

    def test_observation_contains_portfolio_state(self):
        df = build_features(synthetic_df(400))
        e = TradingEngine(df, COSTS, NO_RISK); e.reset()   # NO_RISK: trade_fraction=0.5, no risk-based cap
        obs, *_ = e.step(BUY)
        cash_frac, exposure, _, _, _, in_pos = obs[-6:]
        self.assertAlmostEqual(cash_frac + exposure, 1.0, places=4)
        self.assertEqual(in_pos, 1.0); self.assertGreater(exposure, 0.3)


class TestNoLookahead(unittest.TestCase):
    def test_features_at_t_unchanged_by_future_data(self):
        raw = synthetic_df(700)
        full = build_features(raw)
        cut = 500
        part = build_features(raw.iloc[:cut])
        common = part.index
        cols = [c for c in full.columns if c.startswith("f_")] + ["rsi", "macd_hist", "bb_pctb", "sma_50", "atr"]
        np.testing.assert_allclose(full.loc[common, cols].to_numpy(float), part[cols].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True)

    def test_rule_signals_unchanged_by_future_data(self):
        from strategies.technical_strategies import STRATEGIES
        raw = synthetic_df(700)
        full, part = build_features(raw), build_features(raw.iloc[:500])
        for name, fn in STRATEGIES.items():
            a = fn(full).loc[part.index].to_numpy(); b = fn(part).to_numpy()
            np.testing.assert_array_equal(a, b, err_msg=name)

    def test_engine_results_independent_of_future_bars(self):
        df = build_features(synthetic_df(600))
        rng = np.random.default_rng(3)
        actions = rng.integers(0, 3, 400)
        def run(frame):
            e = TradingEngine(frame, COSTS, RiskLimits(max_exposure=0.8, trade_fraction=0.3, stop_loss=0.04, take_profit=0.08)); e.reset()
            for a in actions[:300]: e.step(int(a))
            return e.equity_curve[:301]
        a = run(df)
        corrupted = df.copy()
        corrupted.iloc[320:, corrupted.columns.get_loc("Close")] *= 5            # change only far-future bars
        corrupted.iloc[320:, corrupted.columns.get_loc("Open")] *= 5
        b = run(corrupted)
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
