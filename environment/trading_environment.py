"""Gymnasium / PettingZoo wrappers around ``TradingEngine``.

``gymnasium`` and ``pettingzoo`` are only needed to *train* with Stable-Baselines3. If they are missing
the classes below still import (as plain Python classes) so the engine logic can be unit-tested; the
helpers that need the real libraries raise a clear ImportError.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from config import AGENT_NAMES, AGENT_PROFILES, AgentProfile, ExecutionConfig
from environment.features import observation_dim
from environment.trading_engine import TradingEngine

try:  # optional heavy dependencies
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:  # pragma: no cover - exercised only where gymnasium is absent
    gym, spaces, _HAS_GYM = None, None, False

try:
    from pettingzoo import ParallelEnv
    _HAS_PZ = True
except ImportError:  # pragma: no cover
    ParallelEnv, _HAS_PZ = object, False

_GymBase = gym.Env if _HAS_GYM else object


def _box(dim: int):
    return spaces.Box(low=-10.0, high=10.0, shape=(dim,), dtype=np.float32) if _HAS_GYM else None


def _discrete():
    return spaces.Discrete(3) if _HAS_GYM else None


class SingleAgentTradingEnv(_GymBase):
    """One agent trading one asset. Observation = normalised market features of the agent's view +
    portfolio state. Actions: 0 HOLD, 1 BUY, 2 SELL (long-only).

    Training episodes start at a random bar (``episode_length`` bars long) so PPO sees many different
    market segments; evaluation uses the whole frame (``random_start=False``, ``episode_length=None``).
    """
    metadata = {"render_modes": []}

    def __init__(self, frame: pd.DataFrame, profile: AgentProfile, execution: Optional[ExecutionConfig] = None,
                 episode_length: Optional[int] = 252, random_start: bool = True, seed: Optional[int] = None):
        if _HAS_GYM:
            super().__init__()
        self.profile = profile
        self.engine = TradingEngine(frame, execution, profile.limits, profile.reward, profile.feature_view)
        self.episode_length = episode_length
        self.random_start = random_start
        self._rng = np.random.default_rng(seed)
        self.observation_space = _box(self.engine.obs_dim)
        self.action_space = _discrete()

    def _bounds(self):
        n = self.engine.n
        if self.episode_length is None or self.episode_length >= n - 1:
            return 0, n - 1
        if not self.random_start:
            return 0, self.episode_length
        start = int(self._rng.integers(0, n - 1 - self.episode_length))
        return start, start + self.episode_length

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if _HAS_GYM:
            super().reset(seed=seed)
        start, end = self._bounds()
        return self.engine.reset(start, end), {}

    def step(self, action):
        obs, reward, done, info = self.engine.step(int(action))
        bankrupt = self.engine.equity <= 0
        terminated = bool(bankrupt)
        truncated = bool(done and not bankrupt)          # reaching the episode end is a time-limit truncation
        return obs, reward, terminated, truncated, {"equity": info["equity"], "date": str(info["date"])}


class MultiAgentTradingEnv(ParallelEnv):
    """PettingZoo parallel environment: the four agents trade the same asset over the same timeline,
    each with its own profile (risk limits, reward shaping, feature view) and its own portfolio.
    Agents do not interact through the market (price-taker assumption, no market impact)."""
    metadata = {"name": "multi_agent_trading_v1", "render_modes": []}

    def __init__(self, frame: pd.DataFrame, execution: Optional[ExecutionConfig] = None,
                 profiles: Optional[Dict[str, AgentProfile]] = None):
        self.profiles = profiles or AGENT_PROFILES
        self.possible_agents = list(self.profiles)
        self.agents = list(self.possible_agents)
        self.engines = {a: TradingEngine(frame, execution, p.limits, p.reward, p.feature_view) for a, p in self.profiles.items()}
        self._spaces = {a: (_box(e.obs_dim), _discrete()) for a, e in self.engines.items()}

    def observation_space(self, agent):
        return self._spaces[agent][0]

    def action_space(self, agent):
        return self._spaces[agent][1]

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        obs = {a: e.reset() for a, e in self.engines.items()}
        return obs, {a: {} for a in self.agents}

    def step(self, actions):
        obs, rew, term, trunc, infos = {}, {}, {}, {}, {}
        for a in list(self.agents):
            eng = self.engines[a]
            o, r, done, info = eng.step(int(actions.get(a, 0)))
            bankrupt = eng.equity <= 0
            obs[a], rew[a] = o, r
            term[a], trunc[a] = bool(bankrupt), bool(done and not bankrupt)
            infos[a] = {"equity": info["equity"]}
        self.agents = [a for a in self.agents if not (term[a] or trunc[a])]
        return obs, rew, term, trunc, infos


def make_single_env(frame, agent: str, execution=None, episode_length=252, random_start=True, seed=None):
    return SingleAgentTradingEnv(frame, AGENT_PROFILES[agent], execution, episode_length, random_start, seed)


def require_rl_libs() -> None:
    if not _HAS_GYM:
        raise ImportError("gymnasium is required for RL training: pip install gymnasium stable-baselines3 torch")
