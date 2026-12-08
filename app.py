"""Multi-Agent RL Trading Research Terminal (paper trading only).

Run:  streamlit run app.py
"""
from __future__ import annotations

import dataclasses
import logging
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from config import AGENT_NAMES, ASSETS, ExecutionConfig, SplitConfig, periods_per_year
from dashboard import (advanced, agent_dashboard, forecast_dashboard, market_overview, risk_dashboard,
                       training_centre, trading_journal)
from dashboard.common import Ctx, banner, get_db, get_manager, inject_theme, models_token
from data.market_data import DataKind, MarketData, MarketDataError, MarketDataService, SyntheticProvider, YahooProvider, split_chronological
from environment.features import build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="RL Trading Research Terminal", page_icon="📈", layout="wide")
inject_theme()


@st.cache_data(show_spinner="Loading market data...", ttl=900)
def load_market(provider: str, symbol: str, mode: str, start: date, end: date, refresh: int) -> MarketData:
    svc = MarketDataService(SyntheticProvider() if provider.startswith("Synthetic") else YahooProvider())
    force = refresh > 0
    if mode.startswith("Latest"):
        return svc.get_latest(symbol, lookback_days=(date.today() - start).days, force_refresh=force)
    return svc.get_historical(symbol, start, end, force_refresh=force)


@st.cache_data(show_spinner=False)
def get_features(df: pd.DataFrame) -> pd.DataFrame:
    return build_features(df)


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📈 RL Trading Terminal")
    st.caption("Paper trading / research only. No broker connection.")
    provider = st.selectbox("Data provider", ["Yahoo Finance (needs internet + yfinance)", "Synthetic (SIMULATED data, offline demo)"])
    symbol = st.selectbox("Asset", list(ASSETS))
    custom = st.text_input("...or custom ticker", "").strip().upper()
    symbol = custom or symbol
    mode = st.radio("Data mode", ["Historical (fixed range)", "Latest available (end-of-day, not real-time)", "Simulated live replay (of historical data)"])
    start = st.date_input("Start date", date.today() - timedelta(days=365 * 6))
    end = st.date_input("End date (historical / replay)", date.today())
    if "refresh" not in st.session_state:
        st.session_state["refresh"] = 0
    if st.button("Refresh data now"):
        st.session_state["refresh"] += 1
        st.cache_data.clear()
    st.divider()
    cap = st.number_input("Initial capital ($)", 1000.0, 10_000_000.0, 10_000.0, 1000.0)
    comm = st.number_input("Commission (bps per side)", 0.0, 100.0, 5.0, 0.5)
    slip = st.number_input("Slippage (bps per fill)", 0.0, 100.0, 5.0, 0.5)
    execution = ExecutionConfig(initial_capital=cap, commission_bps=comm, slippage_bps=slip)
    eval_name = st.selectbox("Evaluation period", ["Test", "Validation", "Train"], help="Test is untouched by training. Train is in-sample.")
    agent = st.selectbox("Selected RL agent", list(AGENT_NAMES))

try:
    md = load_market(provider, symbol, mode, start, end, st.session_state["refresh"])
except (MarketDataError, ValueError) as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

if mode.startswith("Simulated"):
    visible = st.sidebar.slider("Bars revealed so far", 150, len(md.df), len(md.df))
    md = dataclasses.replace(md, df=md.df.iloc[:visible], kind=DataKind.SIMULATED_LIVE)   # causal truncation: no future bars

try:
    feats = get_features(md.df)
    sp = SplitConfig()
    train, val, test = split_chronological(feats, sp.train_frac, sp.val_frac)
except ValueError as exc:
    st.error(f"Not enough data for the train/validation/test split: {exc}. Choose a longer date range.")
    st.stop()

mgr = get_manager()
ctx = Ctx(symbol=symbol, md=md, feats=feats, splits={"Train": train, "Validation": val, "Test": test}, eval_name=eval_name,
          execution=execution, periods_per_year=periods_per_year(symbol), mgr=mgr, db=get_db(), agent=agent,
          models_token=models_token(mgr), freq="D" if ASSETS.get(symbol, {}).get("type") == "crypto" or symbol.endswith("-USD") else "B")

if "SIMULATED" in md.source:
    banner("You are using SYNTHETIC simulated prices - not market data. Results are for software demonstration only.", simulated=True)	
if eval_name == "Train":
    st.warning("Evaluating on the TRAIN split is in-sample for trained agents; results are optimistic.")

tabs = st.tabs(["A · Market", "B · AI Signals", "C · Agent Performance", "D · Risk", "E · LSTM Forecast", "F · Journal",
                "G · Training Centre", "Regimes", "Walk-Forward", "Portfolio", "Paper Trading", "Replay", "Monitoring"])
views = [market_overview.render, agent_dashboard.render_signals, agent_dashboard.render_performance, risk_dashboard.render,
         forecast_dashboard.render, trading_journal.render, training_centre.render, advanced.render_regimes,
         advanced.render_walk_forward, advanced.render_portfolio, advanced.render_paper, agent_dashboard.render_replay,
         advanced.render_monitoring]
for tab, view in zip(tabs, views):
    with tab:
        try:
            view(ctx)
        except Exception as exc:   # one broken panel must not take down the whole terminal
            logging.getLogger("app").exception("panel %s failed", view.__module__)
            st.error(f"This panel failed: {exc}")
