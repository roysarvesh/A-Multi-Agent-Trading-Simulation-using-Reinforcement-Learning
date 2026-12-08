"""B. AI trading signals and C. agent performance (incl. leaderboard, benchmarks, replay)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from backtesting.backtester import comparison_table, latest_decision, leaderboard
from config import AGENT_NAMES, AGENT_PROFILES
from dashboard import charts
from dashboard.common import (Ctx, banner, compute_arena, fmt_money, fmt_pct, show_df, show_plot)
from risk.risk_engine import correlation_of_returns
from strategies.explain import feature_sensitivity, indicator_context


def _need_models(ctx: Ctx) -> bool:
    problem = ctx.mgr.status()[ctx.agent]
    if not problem["ready"]:
        st.warning(f"Agent **{ctx.agent}** is not ready: {problem['problem']}. Train it in the **Training Centre** tab.")
        return True
    return False


def render_signals(ctx: Ctx):
    st.caption(f"Signal for the NEXT bar after {ctx.feats.index[-1].date()} using the last observation of the selected period "
               f"({ctx.eval_name}). Orders would fill at the next open. Simulated paper portfolio - no real money.")
    if _need_models(ctx):
        return
    prof = AGENT_PROFILES[ctx.agent]
    frame = ctx.frame
    d = latest_decision(frame, ctx.mgr.policy(ctx.agent), ctx.execution, prof.limits, prof.reward, prof.feature_view)
    color = {"BUY": "#06d6a0", "SELL": "#ff4d6d", "HOLD": "#ffd166"}[d["action"]]
    c = st.columns(4)
    c[0].markdown(f"<h2 style='color:{color};margin:0'>{d['action']}</h2><span class='small'>{ctx.agent} agent</span>", unsafe_allow_html=True)
    c[1].metric("Portfolio value", fmt_money(d["equity"]))
    c[2].metric("Position", f"{d['units']:.4f}", f"entry {fmt_money(d['avg_entry'])}" if d["avg_entry"] else "flat")
    c[3].metric("Unrealised P&L", fmt_money(d["unrealized_pnl"]))
    if d["halted"]:
        st.warning("Max-daily-loss limit active: new BUY orders are blocked for the next bar.")
    st.info("Confidence is intentionally not shown: PPO action probabilities are not calibrated probabilities of profit.")

    with st.expander("Why this action? (strategy explainability)"):
        st.write("**Indicator context at the last bar**")
        for line in indicator_context(frame.iloc[-1]):
            st.write("• " + line)
        mgr_model = ctx.mgr.get_model(ctx.agent)
        pred = lambda o: int(np.asarray(mgr_model.predict(o, deterministic=True)[0]).item())
        sens = feature_sensitivity(pred, d["obs"], d["feature_names"] + ["cash_frac", "exposure", "unrealized_pnl", "bars_held", "drawdown", "in_position"])
        st.write("**Observation features whose perturbation (set to 0, or shifted by +/-1) would change the action**")
        if sens.empty:
            st.write("The decision is locally stable: no single feature change flips it.")
        else:
            show_df(sens)
        st.caption("Model-agnostic sensitivity check, not a causal attribution of the neural policy.")


def render_performance(ctx: Ctx):
    results = compute_arena(ctx.frame, ctx.execution, ctx.periods_per_year, ctx.models_token, ctx.mgr)
    rl = {k: v for k, v in results.items() if k in AGENT_NAMES}
    banner(f"Evaluation period: <b>{ctx.eval_name}</b> {ctx.frame.index[0].date()} to {ctx.frame.index[-1].date()} - identical data, "
           f"starting capital (${ctx.execution.initial_capital:,.0f}), commission ({ctx.execution.commission_bps} bps) and slippage "
           f"({ctx.execution.slippage_bps} bps) for every entrant.")
    if not rl:
        st.warning("No trained RL agents are ready; showing traditional strategies only. Train agents in the Training Centre.")
    names = st.multiselect("Entrants", list(results), default=list(rl) + ["Buy & Hold"], key="arena_pick")
    pick = {k: results[k] for k in names}
    if not pick:
        return
    table = comparison_table(pick)
    pretty = table.copy()
    for c in ("total_return", "win_rate", "max_drawdown"):
        pretty[c] = (pretty[c] * 100).round(2)
    pretty = pretty.rename(columns={"total_return": "total_return_%", "win_rate": "win_rate_%", "max_drawdown": "max_drawdown_%"})
    show_df(pretty.round(3))
    st.caption("Win rate = share of completed round-trip trades with positive net P&L. Total trades = executed orders (buys + sells).")
    c1, c2 = st.columns(2)
    with c1:
        show_plot(charts.equity_chart(pick), key="perf_eq")
        show_plot(charts.risk_return_chart(pick), key="perf_rr")
        show_plot(charts.monthly_chart(pick), key="perf_month")
    with c2:
        show_plot(charts.drawdown_chart(pick), key="perf_dd")
        rank_by = st.selectbox("Leaderboard metric (risk-adjusted)", ["sharpe", "sortino", "total_return", "max_drawdown"], key="rank_by")
        lb = leaderboard(pick, rank_by)
        show_plot(charts.ranking_chart(lb, rank_by), key="perf_rank")
        show_plot(charts.activity_chart(pick), key="perf_act")
    if len(pick) >= 2:
        st.subheader("Correlation of daily returns")
        corr = correlation_of_returns({k: v.equity.values for k, v in pick.items()})
        show_df(corr.round(2))
    st.subheader("Trade history")
    who = st.selectbox("Entrant", list(pick), key="trade_hist_pick")
    show_df(pick[who].trades)


def render_replay(ctx: Ctx):
    results = compute_arena(ctx.frame, ctx.execution, ctx.periods_per_year, ctx.models_token, ctx.mgr)
    who = st.selectbox("Replay entrant", list(results), key="replay_pick")
    r = results[who]
    i = st.slider("Bar", 1, len(ctx.frame) - 1, len(ctx.frame) - 1, key="replay_bar")
    show_plot(charts.price_trades_chart(ctx.frame, r.fills, i), key="replay_chart")
    row = ctx.frame.index[i]
    act = r.actions.iloc[i - 1] if i - 1 < len(r.actions) else 0
    st.write(f"{row.date()}: decision at previous close -> **{['HOLD', 'BUY', 'SELL'][int(act)]}** (filled at this bar's open), "
             f"portfolio value {fmt_money(r.equity.iloc[i])}, exposure {fmt_pct(r.exposure.iloc[i])}.")
