"""Shared dashboard plumbing: theme, version-tolerant widgets, cached loaders, context object.

NOTE: the Streamlit/Plotly UI could not be executed in the authoring sandbox (libraries unavailable).
It was only syntax-checked and smoke-run against stub modules - see README "Verification status".
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from agents.agent_manager import AgentManager
from backtesting.backtester import BacktestResult, run_backtest
from config import AGENT_PROFILES, BENCHMARK_LIMITS, RULE_STRATEGY_LIMITS, ExecutionConfig
from data.market_data import MarketData
from database.database_manager import DatabaseManager
from strategies.technical_strategies import STRATEGIES, SignalPolicy

log = logging.getLogger(__name__)

AGENT_COLORS = {"conservative": "#4cc9f0", "aggressive": "#ff4d6d", "momentum": "#06d6a0", "mean_reversion": "#c77dff",
                "Buy & Hold": "#ffd166"}

THEME_CSS = """
<style>
.stApp {background:#0b0f14;}
.block-container {padding-top:4.5rem !important; max-width:1500px;}
[data-testid="stHeader"] {background:#0b0f14; z-index:1;}
.banner {position:relative; z-index:2;}
[data-testid="stMetric"] {background:#111821; border:1px solid #1d2733; border-radius:10px; padding:10px 14px;}
[data-testid="stMetricLabel"] {color:#8a99ab;}
.banner {border-left:4px solid #ffd166; background:#161d27; padding:8px 14px; border-radius:6px; margin-bottom:10px; color:#d9e2ec;}
.banner.sim {border-left-color:#c77dff;}
.small {color:#8a99ab; font-size:0.85rem;}
</style>
"""


def inject_theme():
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def show_plot(fig, key: Optional[str] = None):
    """st.plotly_chart across Streamlit versions (``use_container_width`` was replaced by ``width``)."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def banner(text: str, simulated: bool = False):
    st.markdown(f'<div class="banner{" sim" if simulated else ""}">{text}</div>', unsafe_allow_html=True)


@dataclass
class Ctx:
    symbol: str
    md: MarketData
    feats: pd.DataFrame                  # full feature frame (causal)
    splits: Dict[str, pd.DataFrame]      # Train / Validation / Test
    eval_name: str
    execution: ExecutionConfig
    periods_per_year: int
    mgr: AgentManager
    db: DatabaseManager
    agent: str
    models_token: str
    freq: str = "B"

    @property
    def frame(self) -> pd.DataFrame:
        return self.splits[self.eval_name]


@st.cache_resource(show_spinner=False)
def get_manager() -> AgentManager:
    return AgentManager()


@st.cache_resource(show_spinner=False)
def get_db() -> DatabaseManager:
    return DatabaseManager()


def models_token(mgr: AgentManager) -> str:
    return "|".join(f"{a}:{s['trained_at']}" for a, s in mgr.status().items() if s["ready"])


@st.cache_data(show_spinner="Running backtests...", ttl=3600)
def compute_arena(frame: pd.DataFrame, execution: ExecutionConfig, ppy: int, token: str,
                  _mgr: AgentManager) -> Dict[str, BacktestResult]:
    """All trained RL agents + Buy&Hold + every rule strategy on the SAME frame, capital and cost model.
    (``token`` changes when models are retrained so the cache is invalidated.)"""
    out: Dict[str, BacktestResult] = {}
    for a in _mgr.ready_agents():
        p = AGENT_PROFILES[a]
        out[a] = run_backtest(frame, _mgr.policy(a), execution, p.limits, p.reward, p.feature_view, ppy)
    for name, fn in STRATEGIES.items():
        lim = BENCHMARK_LIMITS if name == "Buy & Hold" else RULE_STRATEGY_LIMITS
        out[name] = run_backtest(frame, SignalPolicy(fn(frame), name), execution, lim, None, None, ppy)
    return out


def fmt_pct(x: float, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def fmt_money(x: float) -> str:
    return f"${x:,.2f}"


def get_service_for(source: str):
    """Rebuild a MarketDataService for the provider named in ``MarketData.source`` (used for multi-asset views)."""
    from data.market_data import MarketDataService, SyntheticProvider, YahooProvider
    return MarketDataService(SyntheticProvider() if "synthetic" in source else YahooProvider())
