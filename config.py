"""Central configuration for the multi-agent trading research platform.

Everything here is *paper trading only*. No brokerage connectivity exists anywhere
in this project.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "data" / "cache"
DB_PATH = ROOT / "database" / "trading.db"
ASSETS_DIR = ROOT / "assets"

AGENT_NAMES = ("conservative", "aggressive", "momentum", "mean_reversion")

# Assets offered in the UI. Crypto trades every calendar day (365 bars/year).
ASSETS: Dict[str, Dict] = {
    "AAPL": {"type": "stock", "periods_per_year": 252},
    "MSFT": {"type": "stock", "periods_per_year": 252},
    "TSLA": {"type": "stock", "periods_per_year": 252},
    "NVDA": {"type": "stock", "periods_per_year": 252},
    "SPY": {"type": "stock", "periods_per_year": 252},
    "BTC-USD": {"type": "crypto", "periods_per_year": 365},
    "ETH-USD": {"type": "crypto", "periods_per_year": 365},
}


def periods_per_year(symbol: str) -> int:
    return ASSETS.get(symbol, {}).get("periods_per_year", 252)


# --------------------------------------------------------------------------
# Data splits (chronological; never shuffled)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SplitConfig:
    train_frac: float = 0.60
    val_frac: float = 0.20  # remainder is the untouched test set

    def __post_init__(self):
        if not (0 < self.train_frac < 1 and 0 <= self.val_frac < 1):
            raise ValueError("split fractions must be in (0, 1)")
        if self.train_frac + self.val_frac >= 1:
            raise ValueError("train_frac + val_frac must be < 1 (test set needed)")


# --------------------------------------------------------------------------
# Execution / cost model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecutionConfig:
    initial_capital: float = 10_000.0
    commission_bps: float = 5.0       # per side, on traded notional
    slippage_bps: float = 5.0         # adverse price move on each fill
    allow_fractional: bool = True     # fractional units (crypto-style). False => whole shares
    min_trade_notional: float = 10.0  # ignore dust orders
    risk_free_rate: float = 0.0       # annual; used by Sharpe/Sortino


# --------------------------------------------------------------------------
# Risk limits - ENFORCED by TradingEngine, not just displayed
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskLimits:
    max_exposure: float = 1.0          # max position value / equity (long-only => <= 1 w/o leverage)
    trade_fraction: float = 0.25       # fraction of equity committed per BUY signal
    risk_per_trade: Optional[float] = 0.01  # equity fraction risked if stop-loss hit (None => off)
    stop_loss: Optional[float] = 0.05  # fractional drop from avg entry (None => off)
    take_profit: Optional[float] = 0.10
    max_daily_loss: Optional[float] = 0.03  # block new buys after a bar loss worse than this

    def __post_init__(self):
        if not 0 < self.max_exposure <= 1.0:
            raise ValueError("max_exposure must be in (0, 1]: no leverage is simulated")
        if not 0 < self.trade_fraction <= 1.0:
            raise ValueError("trade_fraction must be in (0, 1]")
        for name in ("risk_per_trade", "stop_loss", "take_profit", "max_daily_loss"):
            v = getattr(self, name)
            if v is not None and not 0 < v < 1:
                raise ValueError(f"{name} must be None or in (0, 1)")


# --------------------------------------------------------------------------
# Reward shaping (risk-adjusted, never pays for merely trading)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RewardConfig:
    risk_aversion: float = 5.0     # penalty on squared step return (variance-style)
    downside_weight: float = 0.0   # extra penalty on squared *negative* step returns
    drawdown_penalty: float = 0.0  # penalty on increases of drawdown
    scale: float = 100.0           # rescale so rewards are O(0.1-1) for PPO stability


@dataclass(frozen=True)
class AgentProfile:
    name: str
    description: str
    limits: RiskLimits
    reward: RewardConfig
    # Subset of market features the agent *sees*. None => all features.
    feature_view: Optional[Tuple[str, ...]] = None


MOMENTUM_FEATURES = (
    "ret_1", "ret_5", "ret_20", "ret_60", "macd_hist", "dist_sma20", "dist_sma50",
    "dist_sma200", "trend_strength",
)
MEAN_REVERSION_FEATURES = (
    "ret_1", "ret_5", "rsi", "bb_pctb", "zscore_20", "dist_sma20", "vol_20", "atr_pct",
)

AGENT_PROFILES: Dict[str, AgentProfile] = {
    "conservative": AgentProfile(
        name="conservative",
        description="Capital preservation: small positions, tight stops, heavy variance/drawdown penalties.",
        limits=RiskLimits(max_exposure=0.50, trade_fraction=0.20, risk_per_trade=0.005,
                          stop_loss=0.03, take_profit=0.06, max_daily_loss=0.015),
        reward=RewardConfig(risk_aversion=20.0, downside_weight=40.0, drawdown_penalty=0.5),
    ),
    "aggressive": AgentProfile(
        name="aggressive",
        description="Return seeking: large positions, wide stops, minimal risk penalties.",
        limits=RiskLimits(max_exposure=1.00, trade_fraction=0.50, risk_per_trade=0.03,
                          stop_loss=0.08, take_profit=0.20, max_daily_loss=0.05),
        reward=RewardConfig(risk_aversion=0.5, downside_weight=0.0, drawdown_penalty=0.0),
    ),
    "momentum": AgentProfile(
        name="momentum",
        description="Trend follower: sees trend/momentum features only, medium risk.",
        limits=RiskLimits(max_exposure=0.80, trade_fraction=0.34, risk_per_trade=0.015,
                          stop_loss=0.06, take_profit=0.15, max_daily_loss=0.03),
        reward=RewardConfig(risk_aversion=5.0, downside_weight=5.0, drawdown_penalty=0.1),
        feature_view=MOMENTUM_FEATURES,
    ),
    "mean_reversion": AgentProfile(
        name="mean_reversion",
        description="Contrarian: sees oscillator/stretch features only, tight take-profit.",
        limits=RiskLimits(max_exposure=0.60, trade_fraction=0.25, risk_per_trade=0.01,
                          stop_loss=0.04, take_profit=0.05, max_daily_loss=0.025),
        reward=RewardConfig(risk_aversion=8.0, downside_weight=10.0, drawdown_penalty=0.2),
        feature_view=MEAN_REVERSION_FEATURES,
    ),
}

# Used for Buy & Hold and as the default for rule-based strategies so that they
# are compared under the same cost model as the RL agents.
BENCHMARK_LIMITS = RiskLimits(max_exposure=1.0, trade_fraction=1.0, risk_per_trade=None,
                              stop_loss=None, take_profit=None, max_daily_loss=None)
RULE_STRATEGY_LIMITS = RiskLimits(max_exposure=1.0, trade_fraction=1.0, risk_per_trade=None,
                                  stop_loss=None, take_profit=None, max_daily_loss=None)


# --------------------------------------------------------------------------
# PPO training
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int = 200_000
    n_steps: int = 1024
    batch_size: int = 128
    n_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    net_arch: Tuple[int, ...] = (64, 64)
    episode_length: Optional[int] = 252   # random-start episodes (None => whole train set)
    seed: int = 42


@dataclass(frozen=True)
class LSTMConfig:
    seq_len: int = 30
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    epochs: int = 60
    patience: int = 8
    batch_size: int = 64
    learning_rate: float = 1e-3
    horizon: int = 10
    seed: int = 42


def with_overrides(obj, **kw):
    return replace(obj, **kw)
