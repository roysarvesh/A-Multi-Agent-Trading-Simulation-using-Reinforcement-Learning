"""Training orchestration + CLI.

    python -m agents.training --symbol AAPL --agents all --timesteps 200000
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from typing import Callable, Dict, Iterable, Optional

from agents.ppo_agent import train_agent
from config import AGENT_NAMES, ExecutionConfig, PPOConfig, SplitConfig, periods_per_year
from data.market_data import MarketDataService, split_chronological
from environment.features import build_features

log = logging.getLogger(__name__)


def prepare_splits(df, split: SplitConfig = SplitConfig()):
    feat = build_features(df)
    return split_chronological(feat, split.train_frac, split.val_frac)


def train_agents(df, agents: Iterable[str], cfg: PPOConfig, execution: Optional[ExecutionConfig] = None,
                 symbol: str = "", split: SplitConfig = SplitConfig(),
                 progress: Optional[Callable[[str, float, dict], None]] = None) -> Dict[str, dict]:
    """Train each agent on the TRAIN split, select on VALIDATION; the TEST split is never used here."""
    train, val, _ = prepare_splits(df, split)
    out = {}
    for a in agents:
        cb = (lambda frac, info, _a=a: progress(_a, frac, info)) if progress else None
        log.info("training %s on %s .. %s", a, train.index[0].date(), train.index[-1].date())
        out[a] = train_agent(a, train, val, cfg, execution, symbol=symbol, periods_per_year=periods_per_year(symbol), progress=cb)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train PPO trading agents (paper trading research only)")
    ap.add_argument("--symbol", default="AAPL")
    ap.add_argument("--start", default=str(date.today() - timedelta(days=365 * 8)))
    ap.add_argument("--end", default=str(date.today()))
    ap.add_argument("--agents", default="all", help="comma list or 'all'")
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    agents = list(AGENT_NAMES) if args.agents == "all" else [a.strip() for a in args.agents.split(",")]
    bad = [a for a in agents if a not in AGENT_NAMES]
    if bad:
        raise SystemExit(f"unknown agents: {bad}")
    md = MarketDataService().get_historical(args.symbol, args.start, args.end)
    print(md.label, "|", md.report.summary())
    cfg = PPOConfig(total_timesteps=args.timesteps, seed=args.seed)
    metas = train_agents(md.df, agents, cfg, symbol=args.symbol,
                         progress=lambda a, f, i: print(f"\r{a:15s} {f:6.1%} val_sharpe={i.get('best_val_sharpe')}", end="", flush=True))
    print()
    for a, m in metas.items():
        print(f"{a}: best validation Sharpe={m['best_val_sharpe']} at step {m['selected_timestep']}")


if __name__ == "__main__":
    main()
