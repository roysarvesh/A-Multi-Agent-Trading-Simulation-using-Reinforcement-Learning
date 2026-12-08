import tempfile
import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from tests.helpers import synthetic_df  # noqa  (adds project root to sys.path)
from data.data_validation import DataValidationError, validate_and_clean
from data.market_data import (DataKind, LiveStreamUnavailable, MarketDataError, MarketDataService,
                              MarketDataProvider, SyntheticProvider, split_chronological)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.df = synthetic_df(200)

    def test_removes_duplicates_and_sorts(self):
        d = pd.concat([self.df, self.df.iloc[[5, 6]]]).sort_index(ascending=False)
        out, rep = validate_and_clean(d)
        self.assertTrue(out.index.is_unique)
        self.assertTrue(out.index.is_monotonic_increasing)
        self.assertEqual(rep.duplicates_removed, 2)
        self.assertEqual(len(out), len(self.df))

    def test_fills_short_gaps_drops_long(self):
        d = self.df.copy()
        d.iloc[10, d.columns.get_loc("Close")] = np.nan
        out, rep = validate_and_clean(d)
        self.assertEqual(len(out), len(d))
        self.assertEqual(rep.rows_filled, 1)
        d2 = self.df.copy()
        d2.iloc[20:26, :4] = np.nan  # 6 consecutive missing > ffill limit 3
        out2, rep2 = validate_and_clean(d2)
        self.assertGreater(rep2.rows_dropped, 0)
        self.assertFalse(out2[["Open", "High", "Low", "Close"]].isna().any().any())

    def test_rejects_nonpositive_prices(self):
        d = self.df.copy()
        d.iloc[30, d.columns.get_loc("Open")] = -5
        out, _ = validate_and_clean(d)
        self.assertTrue((out[["Open", "High", "Low", "Close"]] > 0).all().all())

    def test_repairs_inconsistent_high_low(self):
        d = self.df.copy()
        d.iloc[40, d.columns.get_loc("High")] = d.iloc[40]["Low"] * 0.5
        out, rep = validate_and_clean(d)
        self.assertTrue((out["High"] >= out[["Open", "Close"]].max(axis=1)).all())
        self.assertTrue((out["Low"] <= out[["Open", "Close"]].min(axis=1)).all())

    def test_missing_columns_and_too_short(self):
        with self.assertRaises(DataValidationError):
            validate_and_clean(self.df.drop(columns=["Volume"]))
        with self.assertRaises(DataValidationError):
            validate_and_clean(self.df.iloc[:20])
        with self.assertRaises(DataValidationError):
            validate_and_clean(pd.DataFrame())

    def test_multiindex_and_lowercase(self):
        d = self.df.copy()
        d.columns = pd.MultiIndex.from_product([d.columns, ["AAPL"]])
        out, _ = validate_and_clean(d)
        self.assertEqual(list(out.columns), ["Open", "High", "Low", "Close", "Volume"])
        d2 = self.df.copy(); d2.columns = [c.lower() for c in d2.columns]
        out2, _ = validate_and_clean(d2)
        self.assertIn("Close", out2.columns)


class CountingProvider(MarketDataProvider):
    name = "counting"
    def __init__(self): self.calls = 0
    def fetch(self, symbol, start, end):
        self.calls += 1
        return SyntheticProvider().fetch(symbol, start, end)


class FailingProvider(MarketDataProvider):
    name = "counting"
    def fetch(self, symbol, start, end): raise MarketDataError("network down")


class TestService(unittest.TestCase):
    def test_cache_hit_avoids_second_fetch_and_force_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = CountingProvider()
            svc = MarketDataService(p, cache_dir=tmp)
            a = svc.get_historical("AAPL", "2020-01-01", "2021-12-31")
            b = svc.get_historical("AAPL", "2020-01-01", "2021-12-31")
            self.assertEqual(p.calls, 1)
            self.assertTrue(b.from_cache and not a.from_cache)
            svc.get_historical("AAPL", "2020-01-01", "2021-12-31", force_refresh=True)
            self.assertEqual(p.calls, 2)
            pd.testing.assert_frame_equal(a.df, b.df, check_freq=False)

    def test_stale_cache_fallback_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = MarketDataService(CountingProvider(), cache_dir=tmp)
            good.get_historical("AAPL", "2020-01-01", "2021-12-31")
            bad = MarketDataService(FailingProvider(), cache_dir=tmp)
            r = bad.get_historical("AAPL", "2020-01-01", "2021-12-31", force_refresh=True)
            self.assertTrue(r.from_cache and r.notes)
            with self.assertRaises(MarketDataError):
                MarketDataService(FailingProvider(), cache_dir=tmp + "/empty").get_historical("X", "2020-01-01", "2021-01-01")

    def test_kinds_are_labelled_and_live_stream_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = MarketDataService(SyntheticProvider(), cache_dir=tmp)
            h = svc.get_historical("AAPL", "2020-01-01", "2021-12-31")
            l = svc.get_latest("AAPL", lookback_days=400)
            self.assertEqual(h.kind, DataKind.HISTORICAL); self.assertIn("HISTORICAL", h.label)
            self.assertEqual(l.kind, DataKind.LATEST_AVAILABLE); self.assertIn("NOT real-time", l.label)
            with self.assertRaises(LiveStreamUnavailable):
                svc.live_stream("AAPL")
            feed = svc.simulated_live(h, start_index=50)
            self.assertIn("SIMULATED", feed.label)

    def test_simulated_feed_never_exposes_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = MarketDataService(SyntheticProvider(), cache_dir=tmp)
            h = svc.get_historical("AAPL", "2020-01-01", "2021-12-31")
            feed = svc.simulated_live(h, 10)
            for _ in range(5):
                bar = feed.next_bar()
                self.assertEqual(feed.history().index[-1], bar.name)
            self.assertEqual(len(feed.history()), 15)

    def test_invalid_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(MarketDataError):
                MarketDataService(SyntheticProvider(), cache_dir=tmp).get_historical("A", "2022-01-01", "2021-01-01")

    def test_split_is_chronological_no_overlap(self):
        df = synthetic_df(500)
        tr, va, te = split_chronological(df, 0.6, 0.2)
        self.assertLess(tr.index[-1], va.index[0]); self.assertLess(va.index[-1], te.index[0])
        self.assertEqual(len(tr) + len(va) + len(te), len(df))


if __name__ == "__main__":
    unittest.main()
