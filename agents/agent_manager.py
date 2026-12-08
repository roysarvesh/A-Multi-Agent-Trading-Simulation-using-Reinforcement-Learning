"""Loads/caches trained agents and exposes them as policies for the backtester / paper trader."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

from config import AGENT_NAMES, AGENT_PROFILES, MODELS_DIR
from agents import ppo_agent
from strategies.technical_strategies import RLPolicy

log = logging.getLogger(__name__)


class AgentManager:
    def __init__(self, models_dir: Path | str = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self._models: Dict[str, object] = {}

    def status(self) -> Dict[str, dict]:
        out = {}
        for a in AGENT_NAMES:
            reason = ppo_agent.check_compatible(a, self.models_dir)
            meta = ppo_agent.read_meta(a, self.models_dir) or {}
            out[a] = {"ready": reason is None, "problem": reason, "symbol": meta.get("symbol"),
                      "trained_at": meta.get("trained_at"), "best_val_sharpe": meta.get("best_val_sharpe"),
                      "train_end": meta.get("train_end")}
        return out

    def get_model(self, agent: str, reload: bool = False):
        if reload or agent not in self._models:
            self._models[agent] = ppo_agent.load_model(agent, self.models_dir)   # raises IncompatibleModelError
        return self._models[agent]

    def policy(self, agent: str) -> RLPolicy:
        return RLPolicy(self.get_model(agent), agent)

    def ready_agents(self):
        return [a for a, s in self.status().items() if s["ready"]]

    def unload(self, agent: Optional[str] = None):
        if agent:
            self._models.pop(agent, None)
        else:
            self._models.clear()
