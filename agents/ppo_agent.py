"""PPO training / loading for one agent (Stable-Baselines3).

Model files: ``models/<agent>_ppo.zip`` plus ``models/<agent>_ppo.meta.json`` which records the
observation dimension, feature view, symbol, data period and hyper-parameters so an incompatible
model (e.g. the legacy 6-feature models) is detected instead of crashing or silently misbehaving.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from backtesting.backtester import run_backtest
from config import AGENT_PROFILES, MODELS_DIR, ExecutionConfig, PPOConfig
from environment.features import observation_dim
from environment.trading_environment import make_single_env, require_rl_libs
from strategies.technical_strategies import RLPolicy

log = logging.getLogger(__name__)


class IncompatibleModelError(RuntimeError):
    pass


def model_path(agent: str, models_dir: Path = MODELS_DIR) -> Path:
    return Path(models_dir) / f"{agent}_ppo.zip"


def meta_path(agent: str, models_dir: Path = MODELS_DIR) -> Path:
    return Path(models_dir) / f"{agent}_ppo.meta.json"


def read_meta(agent: str, models_dir: Path = MODELS_DIR) -> Optional[dict]:
    p = meta_path(agent, models_dir)
    return json.loads(p.read_text()) if p.exists() else None


def check_compatible(agent: str, models_dir: Path = MODELS_DIR) -> Optional[str]:
    """Return None if the saved model matches the current observation space, else a reason string."""
    if not model_path(agent, models_dir).exists():
        return "no trained model"
    meta = read_meta(agent, models_dir)
    if meta is None:
        return "model has no metadata file (trained with an older version) - retrain"
    expected = observation_dim(AGENT_PROFILES[agent].feature_view)
    if meta.get("obs_dim") != expected:
        return f"observation size {meta.get('obs_dim')} != expected {expected} - retrain"
    return None


def load_model(agent: str, models_dir: Path = MODELS_DIR):
    reason = check_compatible(agent, models_dir)
    if reason:
        raise IncompatibleModelError(f"{agent}: {reason}")
    from stable_baselines3 import PPO
    return PPO.load(str(model_path(agent, models_dir)), device="cpu")


def train_agent(agent: str, train_frame: pd.DataFrame, val_frame: Optional[pd.DataFrame] = None,
                cfg: Optional[PPOConfig] = None, execution: Optional[ExecutionConfig] = None,
                models_dir: Path = MODELS_DIR, symbol: str = "", periods_per_year: int = 252,
                progress: Optional[Callable[[float, dict], None]] = None, eval_freq: int = 10_000) -> dict:
    """Train one PPO agent on ``train_frame`` only.

    If ``val_frame`` is given, the policy is evaluated on it every ``eval_freq`` timesteps and the model with
    the best validation Sharpe is the one saved (early-stopping style model selection). The validation set is
    NEVER trained on; the test set is never touched here. ``progress(fraction, info)`` is called during training.
    """
    require_rl_libs()
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    cfg = cfg or PPOConfig()
    execution = execution or ExecutionConfig()
    profile = AGENT_PROFILES[agent]
    models_dir = Path(models_dir); models_dir.mkdir(parents=True, exist_ok=True)
    env = make_single_env(train_frame, agent, execution, cfg.episode_length, True, cfg.seed)
    history: List[dict] = []
    best = {"sharpe": -np.inf, "timestep": 0}
    out_zip = model_path(agent, models_dir)

    class Callback(BaseCallback):
        def _on_step(self) -> bool:
            t = self.num_timesteps
            if progress and t % 500 == 0:
                progress(min(t / cfg.total_timesteps, 1.0), {"timesteps": t, "best_val_sharpe": best["sharpe"]})
            if val_frame is not None and t % eval_freq == 0:
                res = run_backtest(val_frame, RLPolicy(self.model, agent), execution, profile.limits, profile.reward,
                                   profile.feature_view, periods_per_year)
                m = res.metrics
                history.append({"timesteps": t, "val_sharpe": m["sharpe"], "val_return": m["total_return"],
                                "val_max_drawdown": m["max_drawdown"], "val_trades": m["total_trades"]})
                if m["sharpe"] > best["sharpe"]:
                    best.update(sharpe=m["sharpe"], timestep=t)
                    self.model.save(str(out_zip))
            return True

    model = PPO("MlpPolicy", env, n_steps=cfg.n_steps, batch_size=cfg.batch_size, n_epochs=cfg.n_epochs,
                learning_rate=cfg.learning_rate, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, clip_range=cfg.clip_range,
                ent_coef=cfg.ent_coef, policy_kwargs={"net_arch": list(cfg.net_arch)}, seed=cfg.seed, device="cpu", verbose=0)
    model.learn(total_timesteps=cfg.total_timesteps, callback=Callback())
    if val_frame is None or not out_zip.exists():     # no validation set (or never improved): keep the final model
        model.save(str(out_zip))
        best.update(timestep=cfg.total_timesteps)
    meta = {"agent": agent, "obs_dim": observation_dim(profile.feature_view), "feature_view": profile.feature_view,
            "symbol": symbol, "train_start": str(train_frame.index[0].date()), "train_end": str(train_frame.index[-1].date()),
            "val_period": [str(val_frame.index[0].date()), str(val_frame.index[-1].date())] if val_frame is not None else None,
            "ppo": asdict(cfg), "best_val_sharpe": None if best["sharpe"] == -np.inf else best["sharpe"],
            "selected_timestep": best["timestep"], "trained_at": datetime.now().isoformat(timespec="seconds"),
            "validation_history": history}
    meta_path(agent, models_dir).write_text(json.dumps(meta, indent=2, default=str))
    if progress:
        progress(1.0, {"timesteps": cfg.total_timesteps, "best_val_sharpe": meta["best_val_sharpe"]})
    return meta
