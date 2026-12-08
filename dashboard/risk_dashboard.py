"""D. Risk analytics."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config import AGENT_NAMES, AGENT_PROFILES, RULE_STRATEGY_LIMITS
from dashboard import charts
from dashboard.common import Ctx, compute_arena, fmt_money, fmt_pct, show_df, show_plot
from risk import risk_engine as rk


def render(ctx: Ctx):
    results = compute_arena(ctx.frame, ctx.execution, ctx.periods_per_year, ctx.models_token, ctx.mgr)
    default = ctx.agent if ctx.agent in results else "Buy & Hold"
    who = st.selectbox("Portfolio", list(results), index=list(results).index(default), key="risk_pick")
    conf = st.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95, key="risk_conf")
    r = results[who]
    rets = r.returns.values
    summ = rk.risk_summary(rets, float(r.equity.iloc[-1]), conf, ctx.periods_per_year, r.equity.values)
    m = r.metrics
    c = st.columns(5)
    c[0].metric(f"1-bar VaR {conf:.0%}", fmt_pct(summ["var_pct"]), f"{fmt_money(summ['var_amount'])} on current value", delta_color="off")
    c[1].metric(f"1-bar CVaR {conf:.0%}", fmt_pct(summ["cvar_pct"]), f"{fmt_money(summ['cvar_amount'])}", delta_color="off")
    c[2].metric("Max drawdown", fmt_pct(summ["max_drawdown"]))
    c[3].metric("Sharpe / Sortino", f"{m['sharpe']:.2f} / {m['sortino']:.2f}" if np.isfinite(m["sortino"]) else f"{m['sharpe']:.2f} / inf")
    c[4].metric("Avg exposure", fmt_pct(m["avg_exposure"]))
    st.caption("VaR/CVaR are historical-simulation losses per bar, shown as a % of portfolio value (and $ on the final value). "
               "Percentage returns, monetary P&L and portfolio value are reported separately.")
    c = st.columns(4)
    c[0].metric("Annualised volatility", fmt_pct(summ["volatility_annual"]))
    c[1].metric("Parametric (Gaussian) VaR", fmt_pct(summ["var_parametric_pct"]))
    c[2].metric("Risk/reward (avg win / avg loss)", "n/a" if not np.isfinite(m["risk_reward"]) else f"{m['risk_reward']:.2f}")
    c[3].metric("Net P&L", fmt_money(m["net_pnl"]))

    fig = go.Figure(go.Histogram(x=rets * 100, nbinsx=60, marker_color="#4895ef"))
    fig.add_vline(x=-summ["var_pct"] * 100, line_color="#ffd166", annotation_text="VaR")
    fig.add_vline(x=-summ["cvar_pct"] * 100, line_color="#ff4d6d", annotation_text="CVaR")
    fig.update_layout(title="Distribution of per-bar returns (%)", **charts.LAYOUT)
    show_plot(fig, key="risk_hist")
    show_plot(charts.drawdown_chart({who: r}), key="risk_dd")

    st.subheader("Risk limits enforced by the trading engine")
    lim = AGENT_PROFILES[who].limits if who in AGENT_NAMES else RULE_STRATEGY_LIMITS
    show_df(__import__("pandas").DataFrame({"limit": ["max exposure", "trade fraction", "risk per trade", "stop-loss", "take-profit", "max daily loss"],
                                            "value": [lim.max_exposure, lim.trade_fraction, lim.risk_per_trade, lim.stop_loss, lim.take_profit, lim.max_daily_loss]}).astype(str))
    stops = int((r.fills["reason"] == "stop_loss").sum()) if len(r.fills) else 0
    tps = int((r.fills["reason"] == "take_profit").sum()) if len(r.fills) else 0
    blocked = sum(1 for x in r.rejections if "daily loss" in x[2])
    st.write(f"Stop-loss exits: **{stops}** | take-profit exits: **{tps}** | BUYs blocked by daily-loss limit: **{blocked}** | "
             f"other rejected orders: **{len(r.rejections) - blocked}**")
