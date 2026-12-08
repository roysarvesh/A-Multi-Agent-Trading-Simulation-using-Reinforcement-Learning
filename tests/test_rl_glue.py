"""Tests for the RL glue that run WITHOUT torch/SB3. (Actual PPO training needs those libraries.)"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import synthetic_df
from agents import ppo_agent
from agents.agent_manager import AgentManager
from config import AGENT_NAMES, AGENT_PROFILES, ExecutionConfig
from environment.features import build_features, observation_dim
from environment.trading_environment import MultiAgentTradingEnv, SingleAgentTradingEnv, _HAS_GYM


class TestSingleEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = build_features(synthetic_df(700))

    def test_reset_step_contract(self):
        env = SingleAgentTradingEnv(self.frame, AGENT_PROFILES["momentum"], episode_length=100, seed=1)
        obs, info = env.reset(seed=1)
        self.assertEqual(obs.shape, (observation_dim(AGENT_PROFILES["momentum"].feature_view),))
        steps, truncated_seen = 0, False
        while True:
            obs, r, term, trunc, info = env.step(steps % 3)
            steps += 1
            self.assertTrue(np.isfinite(obs).all() and np.isfinite(r))
            if term or trunc:
                truncated_seen = trunc
                break
        self.assertEqual(steps, 100)            # episode_length respected
        self.assertTrue(truncated_seen)         # time-limit => truncated, not terminated

    def test_random_start_varies_and_stays_inside_data(self):
        env = SingleAgentTradingEnv(self.frame, AGENT_PROFILES["aggressive"], episode_length=60, seed=0)
        starts = set()
        for _ in range(15):
            env.reset(); starts.add(env.engine.start)
            self.assertLessEqual(env.engine.end, len(self.frame) - 1)
        self.assertGreater(len(starts), 5)

    def test_eval_mode_uses_whole_frame_from_start(self):
        env = SingleAgentTradingEnv(self.frame, AGENT_PROFILES["conservative"], episode_length=None, random_start=False)
        env.reset()
        self.assertEqual((env.engine.start, env.engine.end), (0, len(self.frame) - 1))

    def test_seeded_reset_reproducible(self):
        a = SingleAgentTradingEnv(self.frame, AGENT_PROFILES["conservative"], episode_length=80, seed=5)
        b = SingleAgentTradingEnv(self.frame, AGENT_PROFILES["conservative"], episode_length=80, seed=5)
        a.reset(); b.reset()
        self.assertEqual(a.engine.start, b.engine.start)


class TestMultiEnv(unittest.TestCase):
    def test_four_agents_same_timeline_different_views_and_limits(self):
        frame = build_features(synthetic_df(600))
        env = MultiAgentTradingEnv(frame, ExecutionConfig())
        obs, _ = env.reset()
        self.assertEqual(set(obs), set(AGENT_NAMES))
        dims = {a: o.shape[0] for a, o in obs.items()}
        self.assertEqual(dims["conservative"], dims["aggressive"])
        self.assertNotEqual(dims["momentum"], dims["conservative"])          # feature views differ
        rng = np.random.default_rng(0)
        n = 0
        while env.agents:
            obs, rew, term, trunc, _ = env.step({a: int(rng.integers(0, 3)) for a in env.agents})
            n += 1
        self.assertEqual(n, len(frame) - 1)
        dates = {tuple(e.dates) for e in env.engines.values()}
        self.assertEqual(len(dates), 1)                                      # identical timeline
        self.assertEqual({e.execution.initial_capital for e in env.engines.values()}, {10_000.0})

    def test_profiles_are_genuinely_different(self):
        lim = {a: p.limits for a, p in AGENT_PROFILES.items()}
        self.assertLess(lim["conservative"].max_exposure, lim["aggressive"].max_exposure)
        self.assertLess(lim["conservative"].stop_loss, lim["aggressive"].stop_loss)
        self.assertGreater(AGENT_PROFILES["conservative"].reward.risk_aversion, AGENT_PROFILES["aggressive"].reward.risk_aversion)
        self.assertEqual(len({p.feature_view for p in AGENT_PROFILES.values() if p.feature_view}), 2)


class TestModelCompatibility(unittest.TestCase):
    def test_status_and_incompatibility_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mgr = AgentManager(tmp)
            self.assertTrue(all(not s["ready"] for s in mgr.status().values()))
            # legacy-style model: zip present, no metadata
            ppo_agent.model_path("momentum", tmp).write_bytes(b"x")
            self.assertIn("no metadata", ppo_agent.check_compatible("momentum", tmp))
            # metadata with the legacy observation size (6)
            ppo_agent.meta_path("momentum", tmp).write_text(json.dumps({"obs_dim": 6}))
            self.assertIn("retrain", ppo_agent.check_compatible("momentum", tmp))
            with self.assertRaises(ppo_agent.IncompatibleModelError):
                mgr.get_model("momentum")
            # correct size => compatible
            ppo_agent.meta_path("momentum", tmp).write_text(json.dumps({"obs_dim": observation_dim(AGENT_PROFILES["momentum"].feature_view)}))
            self.assertIsNone(ppo_agent.check_compatible("momentum", tmp))
            self.assertEqual(mgr.ready_agents(), ["momentum"])


if __name__ == "__main__":
    unittest.main()
