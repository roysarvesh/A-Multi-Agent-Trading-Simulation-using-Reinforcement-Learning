"""A. Market overview."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.charts import LAYOUT
from dashboard.common import Ctx, banner, fmt_pct, show_df, show_plot
from strategies.explain import indicator_context
from strategies.regime import detect_regimes


def render(ctx: Ctx):
    df = ctx.feats
    last, prev = df.iloc[-1], df.iloc[-2]
    chg = last["Close"] / prev["Close"] - 1
    regime = detect_regimes(df).iloc[-1].replace("_", " ")
    c = st.columns(5)
    c[0].metric("Asset", ctx.symbol)
    c[1].metric(f"Last close ({df.index[-1].date()})", f"${last['Close']:,.2f}", f"{chg * 100:+.2f}%")
    c[2].metric("Volume (last bar)", f"{last['Volume']:,.0f}")
    c[3].metric("Market regime", regime.title())
    c[4].metric("RSI(14)", f"{last['rsi']:.1f}")
    banner(ctx.md.label, simulated=ctx.md.kind.value == "simulated_live" or "SIMULATED" in ctx.md.source)
    for n in ctx.md.notes:
        st.warning(n)

    view = df.iloc[-300:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name="Price"), row=1, col=1)
    for col, color in (("sma_20", "#ffd166"), ("sma_50", "#4cc9f0"), ("bb_upper", "#555"), ("bb_lower", "#555")):
        fig.add_trace(go.Scatter(x=view.index, y=view[col], mode="lines", name=col, line=dict(width=1, color=color)), row=1, col=1)
    fig.add_trace(go.Bar(x=view.index, y=view["Volume"], name="Volume", marker_color="#2a3a4d"), row=2, col=1)
    fig.update_layout(height=560, xaxis_rangeslider_visible=False, **LAYOUT)
    show_plot(fig, key="mkt_price")

    left, right = st.columns(2)
    with left:
        st.subheader("Technical indicators")
        for line in indicator_context(last):
            st.write("• " + line)
    with right:
        st.subheader("Data quality")
        st.write(f"Rows: {ctx.md.report.rows_out} | source: {ctx.md.source} | from cache: {ctx.md.from_cache}")
        st.caption(ctx.md.report.summary())
        st.caption(f"Fetched at {ctx.md.fetched_at:%Y-%m-%d %H:%M}. Daily bars - not a real-time feed.")
