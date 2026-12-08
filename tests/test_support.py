import unittest

import numpy as np
import pandas as pd

from tests.helpers import make_frame, synthetic_df
from agents.paper_trading import PaperTradingSession
from backtesting.monitoring import monitor_performance
from config import ExecutionConfig, RiskLimits
from database.database_manager import DatabaseManager
from environment.features import build_features, feature_columns, MARKET_FEATURES
from environment.trading_engine import BUY, HOLD, SELL, TradingEngine
from portfolio.portfolio_manager import compare_allocations, inverse_volatility, min_variance, equal_weight
from strategies.explain import feature_sensitivity, indicator_context
from strategies.regime import REGIMES, detect_regimes, regime_performance
from strategies.technical_strategies import STRATEGIES, SignalPolicy


class TestDatabase(unittest.TestCase):
    def test_journal_roundtrip_filter_export(self):
        f = make_frame(opens=[100, 100, 110, 120, 120], closes=[100, 105, 115, 120, 120])
        e = TradingEngine(f, ExecutionConfig(), RiskLimits(trade_fraction=0.5, risk_per_trade=None, stop_loss=None)); e.reset()
        e.step(BUY); e.step(HOLD); e.step(SELL)
        db = DatabaseManager(":memory:")
        n = db.log_trades(e.trades_frame(), "momentum", "AAPL", "backtest", "r1")
        db.log_orders(e.fills_frame(), "momentum", "AAPL", "backtest", "r1")
        db.log_trades(e.trades_frame(), "aggressive", "BTC-USD", "paper", "r2")
        self.assertEqual(n, 1)
        j = db.journal(agent="momentum")
        self.assertEqual(len(j), 1); self.assertAlmostEqual(j.iloc[0]["pnl"], e.trades[0].pnl)
        self.assertEqual(len(db.journal()), 2); self.assertEqual(len(db.journal(source="paper")), 1)
        self.assertEqual(len(db.orders(agent="momentum")), 2)
        db.save_run("r1", "backtest", "momentum", "AAPL", "2020", {"sharpe": 1.2, "x": float("nan")})
        self.assertEqual(len(db.runs("backtest")), 1)
        csv = db.to_csv_bytes(j); xlsx = db.to_excel_bytes(j)
        self.assertIn(b"momentum", csv); self.assertTrue(xlsx[:2] == b"PK")   # xlsx is a zip
        db.clear_journal("paper"); self.assertEqual(len(db.journal()), 1)
        self.assertEqual(db.log_trades(pd.DataFrame(), "a", "b"), 0)


class TestRegime(unittest.TestCase):
    def test_labels_valid_and_causal(self):
        raw = synthetic_df(900)
        full, part = build_features(raw), build_features(raw.iloc[:700])
        a, b = detect_regimes(full), detect_regimes(part)
        self.assertTrue(set(a.unique()) <= set(REGIMES))
        self.assertGreater(a.nunique(), 1)
        pd.testing.assert_series_equal(a.loc[b.index], b, check_freq=False)       # future bars change nothing earlier

    def test_regime_performance_uses_previous_bar_regime(self):
        f = build_features(synthetic_df(600))
        reg = detect_regimes(f)
        rets = f["Close"].pct_change().dropna()
        tab = regime_performance(rets, reg)
        self.assertEqual(int(tab["bars"].sum()), len(rets) - int(reg.shift(1).reindex(rets.index).isna().sum()))


class TestMonitoring(unittest.TestCase):
    def test_detects_degradation(self):
        rng = np.random.default_rng(0)
        good = rng.normal(0.001, 0.008, 300)
        bad = rng.normal(-0.004, 0.015, 60)
        rep = monitor_performance(pd.Series(np.r_[good, bad]))
        self.assertTrue(rep.degraded); self.assertTrue(rep.reasons)
        stable = monitor_performance(pd.Series(rng.normal(0.001, 0.008, 360)))
        self.assertFalse(stable.degraded)
        with self.assertRaises(ValueError): monitor_performance(pd.Series(good[:50]))


class TestExplain(unittest.TestCase):
    def test_sensitivity_finds_the_feature_the_model_uses(self):
        names = ["a", "b", "c"]
        predict = lambda o: BUY if o[1] > 0.5 else HOLD       # decision depends only on feature "b"
        df = feature_sensitivity(predict, np.array([0.0, 1.0, 0.0], dtype=np.float32), names)
        self.assertEqual(list(df["feature"]), ["b"])
        self.assertEqual(df.iloc[0]["base_action"], "BUY")
        self.assertTrue(feature_sensitivity(lambda o: HOLD, np.zeros(3, np.float32), names).empty)

    def test_indicator_context_text(self):
        row = build_features(synthetic_df(400)).iloc[-1]
        lines = indicator_context(row)
        self.assertTrue(any("RSI" in l for l in lines)); self.assertTrue(all(isinstance(l, str) for l in lines))


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.rets = pd.DataFrame({"A": rng.normal(.0005, .01, 600), "B": rng.normal(.0003, .02, 600), "C": rng.normal(.0004, .015, 600)})

    def test_weights_valid_long_only_fully_invested(self):
        for fn in (equal_weight, inverse_volatility, min_variance):
            w = fn(self.rets)
            self.assertAlmostEqual(w.sum(), 1.0, places=6); self.assertTrue((w >= -1e-9).all())
        self.assertGreater(min_variance(self.rets)[0], min_variance(self.rets)[1])      # A is the lowest-vol asset

    def test_compare_allocations_out_of_sample(self):
        out = compare_allocations(self.rets)
        self.assertEqual(out["weights"].shape, (4, 3)); self.assertEqual(len(out["oos_metrics"]), 4)
        with self.assertRaises(ValueError): compare_allocations(self.rets[["A"]])


class TestPaperTrading(unittest.TestCase):
    def test_session_matches_backtest_and_signal_precedes_execution(self):
        from backtesting.backtester import run_backtest
        f = build_features(synthetic_df(500))
        ex = ExecutionConfig(); lim = RiskLimits(max_exposure=1, trade_fraction=1.0, risk_per_trade=None, stop_loss=None, take_profit=None, max_daily_loss=None)
        pol = SignalPolicy(STRATEGIES["MACD Crossover"](f), "macd")
        s = PaperTradingSession(f, pol, ex, lim)
        sig = s.signal(); self.assertIn(sig, ("BUY", "SELL", "HOLD"))
        n0 = len(s.engine.fills)
        s.execute()
        s.run_to_end()
        bt = run_backtest(f, SignalPolicy(STRATEGIES["MACD Crossover"](f), "macd"), ex, lim, liquidate_at_end=False)
        self.assertAlmostEqual(s.engine.equity, float(bt.equity.iloc[-1]), places=6)   # identical engine => identical result
        snap = s.snapshot(); self.assertIn("PAPER TRADING", snap["label"])


if __name__ == "__main__":
    unittest.main()
