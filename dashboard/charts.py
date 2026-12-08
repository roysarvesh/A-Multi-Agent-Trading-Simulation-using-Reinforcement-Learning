"""Plotly figure builders (dark theme)."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from backtesting.backtester import BacktestResult
from dashboard.common import AGENT_COLORS
from risk.risk_engine import drawdown_series

LAYOUT = dict(template="plotly_dark", paper_bgcolor="#0b0f14", plot_bgcolor="#0b0f14",
              margin=dict(l=40, r=20, t=40, b=30), legend=dict(orientation="h", y=-0.15))


def _color(name):
    return AGENT_COLORS.get(name)


def equity_chart(results: Dict[str, BacktestResult], title="Portfolio value (starting capital identical)") -> go.Figure:
    fig = go.Figure()
    for n, r in results.items():
        fig.add_trace(go.Scatter(x=r.equity.index, y=r.equity.values, mode="lines", name=n, line=dict(color=_color(n))))
    fig.update_layout(title=title, yaxis_title="Portfolio value ($)", **LAYOUT)
    return fig


def drawdown_chart(results: Dict[str, BacktestResult]) -> go.Figure:
    fig = go.Figure()
    for n, r in results.items():
        fig.add_trace(go.Scatter(x=r.equity.index, y=drawdown_series(r.equity.values) * 100, mode="lines", name=n, line=dict(color=_color(n))))
    fig.update_layout(title="Drawdown (%)", yaxis_title="% below peak", **LAYOUT)
    return fig


def risk_return_chart(results: Dict[str, BacktestResult]) -> go.Figure:
    fig = go.Figure()
    for n, r in results.items():
        fig.add_trace(go.Scatter(x=[r.metrics["volatility_annual"] * 100], y=[r.metrics["cagr"] * 100], mode="markers+text",
                                 text=[n], textposition="top center", marker=dict(size=14, color=_color(n)), name=n, showlegend=False))
    fig.update_layout(title="Risk vs return (annualised)", xaxis_title="Volatility (%)", yaxis_title="CAGR (%)", **LAYOUT)
    return fig


def ranking_chart(table: pd.DataFrame, col: str = "sharpe") -> go.Figure:
    t = table.sort_values(col, ascending=True)
    fig = go.Figure(go.Bar(x=t[col], y=t.index, orientation="h", marker_color=[_color(i) or "#4895ef" for i in t.index]))
    fig.update_layout(title=f"Ranking by {col}", **LAYOUT)
    return fig


def monthly_chart(results: Dict[str, BacktestResult]) -> go.Figure:
    fig = go.Figure()
    for n, r in results.items():
        m = r.monthly()
        fig.add_trace(go.Bar(x=m.index, y=m.values * 100, name=n, marker_color=_color(n)))
    fig.update_layout(title="Monthly return (%)", barmode="group", **LAYOUT)
    return fig


def activity_chart(results: Dict[str, BacktestResult]) -> go.Figure:
    fig = go.Figure()
    for n, r in results.items():
        f = r.fills
        if len(f):
            m = pd.to_datetime(f["date"]).dt.to_period("M").value_counts().sort_index()
            fig.add_trace(go.Bar(x=m.index.to_timestamp(), y=m.values, name=n, marker_color=_color(n)))
    fig.update_layout(title="Trading activity (orders per month)", barmode="group", **LAYOUT)
    return fig


def price_trades_chart(frame: pd.DataFrame, fills: pd.DataFrame, upto: int | None = None) -> go.Figure:
    df = frame if upto is None else frame.iloc[: upto + 1]
    fig = go.Figure(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"))
    for col, c in (("sma_20", "#ffd166"), ("sma_50", "#4cc9f0")):
        if col in df:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines", name=col.upper(), line=dict(width=1, color=c)))
    if fills is not None and len(fills):
        f = fills[pd.to_datetime(fills["date"]) <= df.index[-1]]
        for side, color, sym in (("BUY", "#06d6a0", "triangle-up"), ("SELL", "#ff4d6d", "triangle-down")):
            s = f[f["side"] == side]
            fig.add_trace(go.Scatter(x=pd.to_datetime(s["date"]), y=s["price"], mode="markers", name=side,
                                     marker=dict(color=color, size=10, symbol=sym)))
    fig.update_layout(title="Price and executed trades", xaxis_rangeslider_visible=False, height=520, **LAYOUT)
    return fig
