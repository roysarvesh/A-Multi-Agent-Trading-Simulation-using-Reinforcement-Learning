"""Advanced features: regimes, walk-forward, portfolio optimisation, paper trading, monitoring."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.paper_trading import LABEL, PaperTradingSession
from backtesting.backtester import walk_forward
from backtesting.monitoring import monitor_performance
from config import AGENT_NAMES, AGENT_PROFILES, ASSETS, RULE_STRATEGY_LIMITS
from dashboard import charts
from dashboard.common import Ctx, compute_arena, fmt_money, fmt_pct, show_df, show_plot
from portfolio.portfolio_manager import compare_allocations
from strategies.regime import detect_regimes, regime_performance
from strategies.technical_strategies import STRATEGIES, RLPolicy, SignalPolicy

COLORS = {"bullish": "rgba(6,214,160,0.12)", "bearish": "rgba(255,77,109,0.12)", "sideways": "rgba(255,209,102,0.08)",
          "high_volatility": "rgba(199,125,255,0.18)"}


def render_regimes(ctx: Ctx):
    reg = detect_regimes(ctx.feats)
    st.caption("Causal rule-based regimes (each bar labelled using data up to that bar only).")
    fig = go.Figure(go.Scatter(x=ctx.feats.index, y=ctx.feats["Close"], line=dict(color="#d9e2ec"), name="Close"))
    block = (reg != reg.shift()).cumsum()
    for _, seg in reg.groupby(block):
        fig.add_vrect(x0=seg.index[0], x1=seg.index[-1], fillcolor=COLORS[seg.iloc[0]], line_width=0)
    fig.update_layout(title="Price with regimes (green=bull, red=bear, yellow=sideways, purple=high vol)", **charts.LAYOUT)
    show_plot(fig, key="reg_chart")
    st.write("Share of time:", reg.value_counts(normalize=True).mul(100).round(1).astype(str).add("%").to_dict())
    results = compute_arena(ctx.frame, ctx.execution, ctx.periods_per_year, ctx.models_token, ctx.mgr)
    who = st.selectbox("Performance by regime for", list(results), key="reg_pick")
    tab = regime_performance(results[who].returns, reg)
    if len(tab):
        show_df(tab.round(3))
        st.caption("Each bar's return is attributed to the regime observed at the PREVIOUS close.")


def render_walk_forward(ctx: Ctx):
    st.caption("Consecutive, non-overlapping unseen windows after an expanding history. Rule strategies need no fitting. "
               "A trained RL agent is evaluated FROZEN (not retrained per fold), so folds that overlap its training period are in-sample - "
               "only fold dates after the agent's train_end are truly out-of-sample.")
    c = st.columns(3)
    n_w = c[0].slider("Windows", 2, 8, 4, key="wf_n")
    min_train = c[1].number_input("Min history (bars)", 100, 1000, 250, 50, key="wf_min")
    options = [a for a in AGENT_NAMES if ctx.mgr.status()[a]["ready"]] + list(STRATEGIES)
    who = c[2].selectbox("Entrant", options, key="wf_pick")
    feats = ctx.feats
    if who in AGENT_NAMES:
        p = AGENT_PROFILES[who]
        factory = lambda train, full: RLPolicy(ctx.mgr.get_model(who), who)
        limits, view = p.limits, p.feature_view
    else:
        factory = lambda train, full: SignalPolicy(STRATEGIES[who](full), who)
        limits, view = RULE_STRATEGY_LIMITS, None
    try:
        wf = walk_forward(feats, factory, int(n_w), int(min_train), ctx.execution, limits, view, ctx.periods_per_year)
    except ValueError as exc:
        st.error(str(exc)); return
    show_df(wf.round({c: 4 for c in wf.select_dtypes("number").columns}))
    fig = go.Figure(go.Bar(x=wf["fold"].astype(str), y=wf["total_return"] * 100, marker_color="#4895ef"))
    fig.update_layout(title="Return per unseen window (%)", **charts.LAYOUT)
    show_plot(fig, key="wf_bar")


def render_portfolio(ctx: Ctx):
    st.caption("Fits long-only weights on the first 60% of the common history and evaluates them on the remaining 40% (out of sample).")
    syms = st.multiselect("Assets (2-5)", list(ASSETS), default=[ctx.symbol] + [s for s in ("MSFT", "SPY") if s != ctx.symbol][:2], key="po_syms")
    if st.button("Compare allocations", key="po_go"):
        from data.market_data import MarketDataService
        from dashboard.common import get_service_for
        try:
            svc = get_service_for(ctx.md.source)
            rets = {}
            for s in syms:
                d = svc.get_historical(s, ctx.md.df.index[0].date(), ctx.md.df.index[-1].date()).df["Close"]
                rets[s] = d.pct_change()
            out = compare_allocations(pd.DataFrame(rets).dropna())
            st.write("**Weights (fitted on training part)**"); show_df(out["weights"].round(3))
            st.write("**Out-of-sample results**"); show_df(out["oos_metrics"].round(4))
            st.caption("Max-Sharpe weights are in-sample optimised and typically unstable; compare their out-of-sample numbers, not their name.")
        except Exception as exc:
            st.error(f"Could not compare allocations: {exc}")


def render_paper(ctx: Ctx):
    st.markdown(f"**{LABEL}**")
    st.caption("Replays the selected period bar by bar. The agent only sees bars up to the current one; fills happen at the next open with costs.")
    options = [a for a in AGENT_NAMES if ctx.mgr.status()[a]["ready"]] + list(STRATEGIES)
    who = st.selectbox("Trader", options, key="pt_pick")
    if st.button("Start / restart session", key="pt_start"):
        if who in AGENT_NAMES:
            p = AGENT_PROFILES[who]
            pol, lim, view = RLPolicy(ctx.mgr.get_model(who), who), p.limits, p.feature_view
        else:
            pol, lim, view = SignalPolicy(STRATEGIES[who](ctx.frame), who), RULE_STRATEGY_LIMITS, None
        st.session_state["paper"] = (who, PaperTradingSession(ctx.frame, pol, ctx.execution, lim, view))
    sess = st.session_state.get("paper")
    if not sess:
        return
    name, s = sess
    c = st.columns(4)
    n = c[0].number_input("Bars to advance", 1, 250, 5, key="pt_n")
    if c[1].button("Advance", key="pt_adv"):
        for _ in range(int(n)):
            if s.finished: break
            s.execute()
    if c[2].button("Run to end", key="pt_end"):
        s.run_to_end()
    if c[3].button("Log trades to journal", key="pt_log") and len(s.engine.trades):
        ctx.db.log_trades(s.engine.trades_frame(), name, ctx.symbol, "paper"); ctx.db.log_orders(s.engine.fills_frame(), name, ctx.symbol, "paper")
        st.success("Logged.")
    snap = s.snapshot()
    m = st.columns(4)
    m[0].metric("Date", str(snap["date"].date())); m[1].metric("Equity", fmt_money(snap["equity"]), fmt_pct(snap["return_pct"]))
    m[2].metric("Unrealised P&L", fmt_money(snap["unrealized_pnl"])); m[3].metric("Realised P&L", fmt_money(snap["realized_pnl"]))
    if not s.finished:
        st.write(f"Current signal (executes at next open): **{s.signal()}**")
    else:
        st.info("Session finished.")
    show_plot(charts.price_trades_chart(ctx.frame, s.engine.fills_frame(), s.engine.t), key="pt_chart")
    show_df(s.engine.fills_frame())


def render_monitoring(ctx: Ctx):
    results = compute_arena(ctx.frame, ctx.execution, ctx.periods_per_year, ctx.models_token, ctx.mgr)
    c = st.columns(3)
    who = c[0].selectbox("Entrant", list(results), key="mon_pick")
    base = c[1].number_input("Baseline bars", 60, 500, 120, 20, key="mon_base")
    rec = c[2].number_input("Recent bars", 20, 120, 40, 10, key="mon_rec")
    try:
        rep = monitor_performance(results[who].returns, int(base), int(rec), ctx.periods_per_year)
    except ValueError as exc:
        st.info(str(exc)); return
    (st.error if rep.degraded else st.success)("Possible deterioration: " + "; ".join(rep.reasons) if rep.degraded else "No significant deterioration detected.")
    st.write(f"Sharpe baseline {rep.baseline_sharpe:.2f} -> recent {rep.recent_sharpe:.2f}; max drawdown {fmt_pct(rep.baseline_max_dd)} -> {fmt_pct(rep.recent_max_dd)}")
    st.caption("Short windows are noisy: treat this as an alert to investigate, not proof of failure.")
