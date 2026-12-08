"""F. Trading journal (SQLite-backed, CSV/Excel export)."""
from __future__ import annotations

import streamlit as st

from config import AGENT_PROFILES
from dashboard.common import Ctx, compute_arena, show_df
from database.database_manager import DatabaseManager


def render(ctx: Ctx):
    results = compute_arena(ctx.frame, ctx.execution, ctx.periods_per_year, ctx.models_token, ctx.mgr)
    with st.expander("Log results to the journal", expanded=False):
        pick = st.multiselect("Entrants to log", list(results), default=[k for k in results if k in AGENT_PROFILES], key="jr_pick")
        if st.button("Log completed trades + orders", key="jr_log"):
            n = 0
            for k in pick:
                r = results[k]
                run_id = f"{ctx.symbol}-{ctx.eval_name}-{k}-{ctx.frame.index[-1].date()}"
                n += ctx.db.log_trades(r.trades, k, ctx.symbol, f"backtest:{ctx.eval_name}", run_id)
                ctx.db.log_orders(r.fills, k, ctx.symbol, f"backtest:{ctx.eval_name}", run_id)
                ctx.db.save_run(run_id, "backtest", k, ctx.symbol, ctx.eval_name, r.metrics)
            st.success(f"Logged {n} trades (re-logging the same period adds duplicates; use Clear first).")
    c = st.columns(4)
    agents = ["(all)"] + sorted(set(ctx.db.journal()["agent"])) if len(ctx.db.journal()) else ["(all)"]
    agent = c[0].selectbox("Agent", agents, key="jr_agent")
    sym = c[1].text_input("Symbol filter", "", key="jr_sym").strip().upper() or None
    df = ctx.db.journal(None if agent == "(all)" else agent, sym)
    if c[3].button("Clear journal", key="jr_clear"):
        ctx.db.clear_journal(); st.rerun()
    if df.empty:
        st.info("The journal is empty. Log backtest results above or run the paper-trading simulator (Advanced tab).")
        return
    view = df.rename(columns={"entry_date": "entry_time", "exit_date": "exit_time", "agent": "agent_responsible", "pnl": "profit_loss"})
    show_df(view)
    st.caption("Entry/exit prices are executed prices including slippage; profit_loss is net of commissions.")
    c = st.columns(2)
    c[0].download_button("Download CSV", DatabaseManager.to_csv_bytes(view), "trading_journal.csv", "text/csv", key="jr_csv")
    c[1].download_button("Download Excel", DatabaseManager.to_excel_bytes(view), "trading_journal.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="jr_xlsx")
