"""E. LSTM forecast."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config import LSTMConfig
from dashboard import charts
from dashboard.common import Ctx, show_df, show_plot


def render(ctx: Ctx):
    st.caption("The LSTM predicts next-bar log returns from past returns only (chronological train/val/test, scaler fit on train, early "
               "stopping on validation). Forecasts are model output, never guaranteed prices.")
    c = st.columns(4)
    seq = c[0].slider("Sequence length", 10, 90, 30, key="lstm_seq")
    epochs = c[1].slider("Max epochs", 10, 200, 60, key="lstm_ep")
    patience = c[2].slider("Early-stop patience", 3, 20, 8, key="lstm_pat")
    horizon = c[3].slider("Forecast horizon (bars)", 3, 30, 10, key="lstm_hor")
    key = (ctx.symbol, str(ctx.feats.index[-1]), seq, epochs, patience, horizon)
    if st.button("Train / refresh forecast", key="lstm_train"):
        bar = st.progress(0.0, text="Training LSTM...")
        try:
            from forecasting.lstm_model import train_and_forecast
            cfg = LSTMConfig(seq_len=seq, epochs=epochs, patience=patience, horizon=horizon)
            res = train_and_forecast(ctx.md.df["Close"], cfg, horizon, ctx.freq,
                                     progress=lambda e, tl, vl: bar.progress(min(e / epochs, 1.0), text=f"epoch {e}: train {tl:.4f} val {vl:.4f}"))
            st.session_state["forecast"] = (key, res)
        except ImportError as exc:
            st.error(str(exc))
        except Exception as exc:  # surface data-too-short etc. without crashing the app
            st.error(f"Forecast failed: {exc}")
        bar.empty()
    stored = st.session_state.get("forecast")
    if not stored or stored[0] != key:
        st.info("Press **Train / refresh forecast**. Results are kept in the session until settings or data change.")
        return
    res = stored[1]
    m, b = res.metrics, res.baseline
    c = st.columns(5)
    c[0].metric("MAE (test, $)", f"{m['mae']:.3f}", f"naive {b['mae']:.3f}", delta_color="off")
    c[1].metric("RMSE (test, $)", f"{m['rmse']:.3f}", f"naive {b['rmse']:.3f}", delta_color="off")
    c[2].metric("Directional accuracy", f"{m['directional_accuracy'] * 100:.1f}%")
    c[3].metric("Epochs run / best", f"{res.epochs_run} / {res.best_epoch}")
    c[4].metric("Beats random-walk baseline?", "Yes" if res.beats_baseline else "No")
    if not res.beats_baseline:
        st.warning("The model does not beat the naive 'tomorrow = today' baseline on MAE, which is common for daily prices. "
                   "Treat its output as having no demonstrated predictive value.")
    hist = ctx.md.df["Close"].iloc[-250:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual price", line=dict(color="#d9e2ec")))
    fig.add_trace(go.Scatter(x=res.test_dates, y=res.test_predicted, name="One-step prediction (test)", line=dict(color="#4cc9f0", dash="dot")))
    fig.add_trace(go.Scatter(x=res.future_dates, y=res.future_hi, line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=res.future_dates, y=res.future_lo, fill="tonexty", fillcolor="rgba(255,209,102,0.2)", line=dict(width=0), name="Approx. 80% band"))
    fig.add_trace(go.Scatter(x=res.future_dates, y=res.future_mean, name="Forecast path", line=dict(color="#ffd166")))
    fig.update_layout(title="Actual vs predicted vs forecast", **charts.LAYOUT)
    show_plot(fig, key="fc_main")
    c1, c2 = st.columns(2)
    with c1:
        e = go.Figure(go.Scatter(x=res.test_dates, y=res.test_error, line=dict(color="#ff4d6d")))
        e.update_layout(title="Forecast error (predicted - actual, $)", **charts.LAYOUT)
        show_plot(e, key="fc_err")
    with c2:
        import pandas as pd
        h = pd.DataFrame(res.history).set_index("epoch")
        l = go.Figure([go.Scatter(x=h.index, y=h[c_], name=c_) for c_ in ("train_loss", "val_loss")])
        l.update_layout(title="Training / validation loss", **charts.LAYOUT)
        show_plot(l, key="fc_loss")
    st.caption(res.disclaimer)
