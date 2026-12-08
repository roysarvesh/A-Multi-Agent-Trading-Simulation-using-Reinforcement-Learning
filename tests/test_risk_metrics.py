import math
import unittest

import numpy as np
import pandas as pd

from tests.helpers import make_frame  # noqa
from backtesting.performance_metrics import (cagr, monthly_returns, sharpe_ratio, sortino_ratio, total_return,
                                             trade_stats)
from config import RiskLimits
from risk import risk_engine as rk


class TestRisk(unittest.TestCase):
    def test_var_cvar_known_values(self):
        r = np.arange(-10, 90) / 100.0           # -0.10 ... +0.89, 100 points
        q = np.quantile(r, 0.05)
        self.assertAlmostEqual(rk.var_historical(r, 0.95), -q)
        tail = r[r <= q]
        self.assertAlmostEqual(rk.cvar_historical(r, 0.95), -tail.mean())
        self.assertGreaterEqual(rk.cvar_historical(r, 0.95), rk.var_historical(r, 0.95))

    def test_var_is_positive_loss_and_zero_when_all_gains(self):
        self.assertEqual(rk.var_historical([0.01, 0.02, 0.03], 0.95), 0.0)
        self.assertGreater(rk.var_historical([-0.05, -0.01, 0.02, 0.01, -0.03], 0.8), 0.0)

    def test_cvar_ge_var_on_random_data(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            r = rng.standard_t(4, 500) * 0.01
            for c in (0.9, 0.95, 0.99):
                self.assertGreaterEqual(rk.cvar_historical(r, c) + 1e-12, rk.var_historical(r, c))

    def test_parametric_var_matches_normal_formula(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0.0, 0.01, 200000)
        self.assertAlmostEqual(rk.var_parametric(r, 0.95), 1.645 * 0.01, delta=2e-4)

    def test_empty_inputs_safe(self):
        self.assertEqual(rk.var_historical([], 0.95), 0.0)
        self.assertEqual(rk.cvar_historical([np.nan], 0.95), 0.0)
        self.assertEqual(rk.max_drawdown([]), 0.0)

    def test_max_drawdown(self):
        self.assertAlmostEqual(rk.max_drawdown([100, 120, 90, 110, 80, 130]), 80 / 120 - 1)
        self.assertEqual(rk.max_drawdown([100, 101, 102]), 0.0)

    def test_volatility_annualisation(self):
        r = np.array([0.01, -0.01] * 50)
        self.assertAlmostEqual(rk.portfolio_volatility(r, 252), r.std(ddof=1) * math.sqrt(252))

    def test_risk_reward(self):
        self.assertAlmostEqual(rk.risk_reward_ratio([10, 20, -5, -5]), 3.0)
        self.assertEqual(rk.risk_reward_ratio([-1, -2]), 0.0)
        self.assertTrue(math.isinf(rk.risk_reward_ratio([1, 2])))

    def test_correlation_uses_returns_not_levels(self):
        a = np.cumsum(np.ones(100)) + 100                     # trending equity
        b = np.cumsum(np.ones(100)) * 2 + 100                 # also trending (levels highly correlated)
        rng = np.random.default_rng(2)
        c = 100 * np.cumprod(1 + rng.normal(0, .01, 100))
        corr = rk.correlation_of_returns({"a": a, "b": b, "c": c})
        self.assertAlmostEqual(corr.loc["a", "a"], 1.0)
        self.assertLess(abs(corr.loc["a", "c"]), 0.5)

    def test_buy_notional_rules(self):
        lim = RiskLimits(max_exposure=0.5, trade_fraction=0.4, risk_per_trade=0.01, stop_loss=0.05)
        # risk cap: 10000*0.01/0.05 = 2000 < 0.4*10000
        self.assertAlmostEqual(rk.buy_notional(10000, 10000, 0, lim, 0.001), 2000)
        # exposure headroom: max 5000 total, 4500 already held => 500
        lim2 = RiskLimits(max_exposure=0.5, trade_fraction=1.0, risk_per_trade=None, stop_loss=None)
        self.assertAlmostEqual(rk.buy_notional(10000, 5500, 4500, lim2, 0.001), 500)
        # cash cap incl. commission
        lim3 = RiskLimits(max_exposure=1.0, trade_fraction=1.0, risk_per_trade=None, stop_loss=None)
        self.assertAlmostEqual(rk.buy_notional(10000, 1000, 9000, lim3, 0.01), 1000 / 1.01)
        self.assertEqual(rk.buy_notional(0, 0, 0, lim3, 0.0), 0.0)

    def test_daily_loss_breach_uses_fraction_of_prior_close(self):
        lim = RiskLimits(max_daily_loss=0.02)
        self.assertTrue(rk.daily_loss_breached(10000, 9800, lim))
        self.assertFalse(rk.daily_loss_breached(10000, 9801, lim))
        self.assertFalse(rk.daily_loss_breached(10000, 9000, RiskLimits(max_daily_loss=None)))

    def test_limits_validation(self):
        with self.assertRaises(ValueError): RiskLimits(max_exposure=1.5)
        with self.assertRaises(ValueError): RiskLimits(stop_loss=1.2)


class TestMetrics(unittest.TestCase):
    def test_sharpe_known(self):
        r = np.array([0.01, 0.02, -0.01, 0.0, 0.03])
        expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
        self.assertAlmostEqual(sharpe_ratio(r, 0.0, 252), expected)
        self.assertEqual(sharpe_ratio([0.01] * 10), 0.0)  # zero variance
        # risk-free shifts the mean
        self.assertLess(sharpe_ratio(r, 0.10, 252), sharpe_ratio(r, 0.0, 252))

    def test_sortino_known(self):
        r = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
        dd = math.sqrt(np.mean(np.minimum(r, 0) ** 2))
        self.assertAlmostEqual(sortino_ratio(r, 0.0, 252), r.mean() / dd * math.sqrt(252))
        self.assertTrue(math.isinf(sortino_ratio([0.01, 0.02, 0.03])))

    def test_total_return_and_cagr(self):
        e = [100.0] + [100.0] * 251 + [121.0]  # 252 periods => 1 year
        self.assertAlmostEqual(total_return(e), 0.21)
        self.assertAlmostEqual(cagr(e, 252), 0.21, places=6)

    def test_trade_stats(self):
        t = pd.DataFrame({"pnl": [100.0, -50.0, 30.0, -20.0, 0.0], "bars_held": [3, 4, 5, 6, 7]})
        s = trade_stats(t)
        self.assertEqual((s["round_trips"], s["winning_trades"], s["losing_trades"]), (5, 2, 2))
        self.assertAlmostEqual(s["win_rate"], 0.4)
        self.assertAlmostEqual(s["profit_factor"], 130 / 70)
        self.assertAlmostEqual(s["risk_reward"], 65 / 35)

    def test_monthly_returns(self):
        idx = pd.to_datetime(["2022-01-31", "2022-02-15", "2022-02-28", "2022-03-31"])
        m = monthly_returns(pd.Series([100.0, 110.0, 121.0, 108.9], index=idx))
        self.assertAlmostEqual(m.iloc[0], 0.0)
        self.assertAlmostEqual(m.iloc[1], 0.21)
        self.assertAlmostEqual(m.iloc[2], 108.9 / 121 - 1)


if __name__ == "__main__":
    unittest.main()
