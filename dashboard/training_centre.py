"""G. Training centre."""
from __future__ import annotations

import io
import zipfile

import streamlit as st

from agents import ppo_agent
from agents.training import train_agents
from config import AGENT_NAMES, MODELS_DIR, PPOConfig
from dashboard.common import Ctx, show_df
import pandas as pd


def render(ctx: Ctx):
    st.warning("Training uses ONLY the Train split and selects checkpoints on the Validation split; the Test split is never used. "
               "Training can take many minutes per agent on a CPU. Models trained on one asset are specific to that asset's data.")
    show_df(pd.DataFrame(ctx.mgr.status()).T.astype(str))
    c = st.columns(4)
    which = c[0].selectbox("Agent", ["all agents"] + list(AGENT_NAMES), key="tr_agent")
    steps = c[1].number_input("Total timesteps", 5_000, 5_000_000, 100_000, 5_000, key="tr_steps")
    ep_len = c[2].number_input("Episode length (bars)", 60, 2000, 252, 20, key="tr_eplen")
    seed = c[3].number_input("Seed", 0, 10_000, 42, key="tr_seed")
    if st.button("Start training", type="primary", key="tr_go"):
        agents = list(AGENT_NAMES) if which == "all agents" else [which]
        cfg = PPOConfig(total_timesteps=int(steps), episode_length=int(ep_len), seed=int(seed))
        bar, info = st.progress(0.0), st.empty()
        done_agents = {"n": 0}

        def cb(agent, frac, i):
            bar.progress(min((done_agents["n"] + frac) / len(agents), 1.0))
            info.write(f"Training **{agent}**: {frac:.0%} | steps {i.get('timesteps')} | best validation Sharpe {i.get('best_val_sharpe')}")
            if frac >= 1.0:
                done_agents["n"] += 1
        try:
            metas = train_agents(ctx.md.df, agents, cfg, ctx.execution, ctx.symbol, progress=cb)
            ctx.mgr.unload()
            st.cache_data.clear()
            st.success("Training finished. " + ", ".join(f"{a}: val Sharpe {m['best_val_sharpe']}" for a, m in metas.items()))
        except ImportError as exc:
            st.error(f"{exc}")
        except Exception as exc:
            st.error(f"Training failed: {exc}")
    st.subheader("Save / load models")
    c = st.columns(2)
    sel = c[0].selectbox("Model", list(AGENT_NAMES), key="tr_model_sel")
    zp, mp = ppo_agent.model_path(sel), ppo_agent.meta_path(sel)
    if zp.exists() and mp.exists():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.write(zp, zp.name); z.write(mp, mp.name)
        c[0].download_button("Download model bundle", buf.getvalue(), f"{sel}_bundle.zip", "application/zip", key="tr_dl")
    up = c[1].file_uploader("Load a model bundle (.zip from this app)", type="zip", key="tr_up")
    if up is not None and st.button("Import bundle", key="tr_imp"):
        try:
            with zipfile.ZipFile(up) as z:
                names = [n for n in z.namelist() if n.endswith("_ppo.zip") or n.endswith("_ppo.meta.json")]
                if len(names) != 2 or any("/" in n or ".." in n or n.split("_ppo")[0] not in AGENT_NAMES for n in names):
                    raise ValueError("bundle must contain exactly <agent>_ppo.zip and <agent>_ppo.meta.json")
                for n in names:
                    (MODELS_DIR / n).write_bytes(z.read(n))
            ctx.mgr.unload(); st.cache_data.clear()
            st.success("Imported. Incompatible models are flagged in the status table above.")
        except Exception as exc:
            st.error(f"Import failed: {exc}")
    if st.button("Reload models from disk", key="tr_reload"):
        ctx.mgr.unload(); st.cache_data.clear(); st.rerun()
