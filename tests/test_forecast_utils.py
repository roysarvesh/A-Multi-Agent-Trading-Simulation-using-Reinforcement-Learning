import unittest

import numpy as np
import pandas as pd

from tests.helpers import synthetic_df
from forecasting.forecast_utils import (fit_scaler, horizon_interval, log_returns, make_windows, naive_baseline,
                                        price_metrics, residual_interval, split_targets)


class TestForecastUtils(unittest.TestCase):
    def setUp(self):
        self.close = synthetic_df(800)["Close"]
        self.r = log_returns(self.close).to_numpy()
        self.seq = 30

    def test_splits_are_chronological_and_disjoint(self):
        s = split_targets(len(self.r), self.seq)
        self.assertLess(s.train.max(), s.val.min()); self.assertLess(s.val.max(), s.test.min())
        self.assertEqual(len(np.intersect1d(s.train, s.val)) + len(np.intersect1d(s.val, s.test)), 0)
        self.assertGreaterEqual(s.train.min(), self.seq + 1)

    def test_window_never_contains_its_own_target_or_future(self):
        s = split_targets(len(self.r), self.seq)
        X, y = make_windows(self.r, s.test, self.seq)
        j = s.test[7]
        np.testing.assert_allclose(X[7, :, 0], self.r[j - self.seq:j]); self.assertAlmostEqual(float(y[7]), float(self.r[j]), places=6)
        # corrupt returns at rows >= j: window for j must not change
        r2 = self.r.copy(); r2[j:] = 99.0
        X2, _ = make_windows(r2, s.test[7:8], self.seq)
        np.testing.assert_array_equal(X[7], X2[0])

    def test_train_windows_use_no_val_or_test_rows(self):
        s = split_targets(len(self.r), self.seq)
        X, _ = make_windows(self.r, s.train, self.seq)
        r2 = self.r.copy(); r2[s.val.min():] = 1e3
        X2, _ = make_windows(r2, s.train, self.seq)
        np.testing.assert_array_equal(X, X2)

    def test_scaler_fit_on_train_only(self):
        s = split_targets(len(self.r), self.seq)
        mu, sd = fit_scaler(self.r[s.train])
        self.assertAlmostEqual(mu, float(np.mean(self.r[s.train]))); self.assertAlmostEqual(sd, float(np.std(self.r[s.train])))

    def test_metrics_known_values(self):
        actual = np.array([100.0, 102.0, 101.0, 105.0]); prev = np.array([99.0, 100.0, 102.0, 101.0]); pred = np.array([101.0, 101.0, 100.0, 104.0])
        m = price_metrics(actual, pred, prev)
        self.assertAlmostEqual(m["mae"], np.mean([1, 1, 1, 1])); self.assertAlmostEqual(m["rmse"], 1.0)
        # true moves: +1,+2,-1,+4 ; predicted moves: +2,+1,-2,+3 => all signs match
        self.assertEqual(m["directional_accuracy"], 1.0)
        b = naive_baseline(actual, prev); self.assertAlmostEqual(b["mae"], np.mean([1, 2, 1, 4]))

    def test_interval_and_horizon(self):
        res = np.random.default_rng(0).normal(0, 0.01, 2000)
        lo, hi = residual_interval(res, 0.8)
        self.assertLess(lo, 0); self.assertGreater(hi, 0); self.assertAlmostEqual(hi, 1.2816 * 0.01, delta=1.5e-3)
        mid, l, h = horizon_interval(100.0, np.zeros(10), lo, hi)
        self.assertTrue(np.allclose(mid, 100.0)); self.assertTrue((l < mid).all() and (h > mid).all())
        self.assertTrue(np.all(np.diff(h - l) > 0))            # band widens with horizon

    def test_too_short_series(self):
        with self.assertRaises(ValueError): split_targets(80, 30)


if __name__ == "__main__":
    unittest.main()
