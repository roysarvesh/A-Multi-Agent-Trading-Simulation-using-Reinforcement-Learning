# Multi-Agent RL Trading Research Platform (paper trading only)

Four PPO agents (conservative, aggressive, momentum, mean-reversion) trade the same asset under identical
data, capital, costs and period, and are compared with Buy & Hold and eight classical strategies. Includes a risk
engine, walk-forward testing, regime detection, an LSTM forecaster, a trading journal and a Streamlit terminal.

**Research/education software. Simulated money only - there is no brokerage integration. Not financial advice.
Past or simulated performance does not predict future results.**

## Verification status (read this first)

The upgrade was developed in a sandbox **without** torch, stable-baselines3, gymnasium, pettingzoo, streamlit, plotly,
yfinance and internet access. What that means:

| Component | Status |
|---|---|
| Trading engine, costs, risk limits, reward, features, strategies, backtester, metrics, walk-forward, regimes, monitoring, portfolio optimiser, SQLite journal, data layer/validation/cache, paper-trading session, LSTM split/leakage/metric utilities, RL environment wrappers (logic) | **Unit-tested** (`python -m unittest discover -s tests -t .`) |
| PPO training (`agents/ppo_agent.py`), LSTM network (`forecasting/lstm_model.py`), Yahoo download, real PettingZoo/Gymnasium API conformance | **Written but NOT executed** - needs `torch`, `stable-baselines3`, `gymnasium`, `yfinance` |
| Streamlit dashboard | **Not run in a real Streamlit.** Syntax-checked, and every panel executed once against stub `streamlit`/`plotly` modules (with and without a fake model) to catch Python errors in our own logic. Real widget/chart behaviour, button callbacks and layout are unverified. |
| Trained agents | **None are shipped.** No RL performance numbers exist and none are claimed. |

Please run the test suite and the training step on your machine and report any failure.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -t .              # engine/risk/data tests (no GPU/internet needed)
python -m agents.training --symbol AAPL --agents all --timesteps 200000   # train all four agents (CPU, several minutes each)
streamlit run app.py
```
Train one agent: `--agents momentum`. Offline demo: choose provider **Synthetic (SIMULATED)** in the sidebar
(clearly labelled fake prices - for demonstrating the software only). Training can also be started from the **Training Centre** tab.

## What was wrong in the original project

1. **Reward was always exactly 0.** `step()` valued the portfolio before and after a trade at the *same* price and charged no costs,
   so buying/selling never changed value. All four models were trained ~500k steps on a constant reward: they learned nothing.
2. The four "different" agents shared the same environment, reward and observations - they differed only by name.
3. Trained and evaluated on the same 2020-2024 data (no train/validation/test split); "current price" was the last row of a fixed history.
4. Observations were raw and unnormalised (`balance, holdings, Close, RSI, SMA_20, MACD`); trades were always 1 share.
5. Metrics: returns were dollar differences (not %), Sharpe not annualised, "win rate" counted steps with positive reward (always 0),
   VaR/CVaR on dollar differences with `<` instead of `<=`, correlation computed on equity *levels*.
6. Charts used an integer index after `reset_index()`; the forecast date range was built from an integer.
7. LSTM: scaler fit on all data (leakage), 5 full-batch epochs, no validation, retrained on every Streamlit rerun.
8. Models reloaded and backtests recomputed on every rerun; manual BUY/SELL buttons never used the RL model; hardcoded $10,000 daily loss limit.
9. README described functions/features that did not exist; `requirements.txt` listed the stdlib `asyncio`.

The original code is kept in `legacy/`; the old models are in `models/legacy/` (incompatible, see the note there).

## Architecture

```
config.py                     all dataclass configs, agent profiles, assets
data/market_data.py           providers (Yahoo, CSV, Synthetic), cache + TTL, historical/latest/simulated-live separation
data/data_validation.py       dedupe, sort, gap fill, OHLC repair, outlier flags, min-rows
strategies/indicators.py      causal RSI/MACD/SMA/EMA/Bollinger/ATR/vol/z-score (no `ta` dependency)
strategies/technical_strategies.py   RSI, MACD, MA cross, Bollinger, momentum, mean-reversion, volatility, trend, Buy&Hold
strategies/regime.py, explain.py     regime detection; indicator context + model-agnostic feature sensitivity
environment/features.py       normalised causal features
environment/trading_engine.py single source of truth: accounting, costs, risk limits, reward
environment/trading_environment.py   Gymnasium single-agent env + PettingZoo parallel multi-agent env
risk/risk_engine.py           VaR, CVaR, volatility, drawdown, risk/reward, position sizing, limit checks
backtesting/                  backtester, battle arena, leaderboard, walk-forward, metrics, monitoring
agents/                       PPO training/loading (+compatibility check), manager, paper-trading session, CLI
forecasting/                  leakage-safe utilities (tested) + PyTorch LSTM
portfolio/portfolio_manager.py   equal-weight / inverse-vol / min-variance / max-Sharpe, out-of-sample comparison
database/database_manager.py  SQLite journal, runs, CSV/Excel export
dashboard/, app.py            Streamlit terminal (tabs A-G + regimes, walk-forward, portfolio, paper trading, replay, monitoring)
tests/                        unittest suite (pytest-compatible)
```

### Trading model (no look-ahead)
At step *t* the agent sees features from data up to the **close of bar t**. Its action (HOLD/BUY/SELL, long-only, no leverage)
fills at the **open of bar t+1** with commission and adverse slippage. Stop-loss/take-profit are checked against bar t+1's
open/low/high (gap-aware; stop wins if both are touched). Orders are sized by `trade_fraction`, capped by `risk_per_trade / stop_loss`,
`max_exposure` and available cash. After a bar whose loss exceeds `max_daily_loss`, new BUYs are blocked for the next bar
(on daily data a "day" is one bar). All of this is enforced in the engine, not the UI; tests cover each rule and a test corrupts future prices to prove the past is unaffected.

### RL design
* **Observation**: ~15 normalised causal market features (fixed transforms, clipped to +-5, no dataset-fitted scaling) + 6 portfolio features
  (cash fraction, exposure, unrealised P&L, bars held, drawdown, in-position). Momentum and mean-reversion agents see *different feature subsets*.
* **Reward**: `scale * (r - lambda*r^2 - lambda_down*min(r,0)^2 - lambda_dd*drawdown_increase)` with `r` the net-of-cost step return.
  Nothing rewards buying/selling per se (a test shows churning in a flat market is penalised by costs). Profiles differ in
  risk limits and penalty weights.
* **Training**: SB3 PPO, random-start 252-bar episodes on the *train* split, checkpoint chosen by **validation** Sharpe, test split never touched.
  Models save with metadata (`*.meta.json`); incompatible models are detected and refused.
* Whether the trained agents *behave* differently or beat Buy & Hold is an empirical question you must check after training - nothing guarantees it.

### LSTM
Univariate next-bar log-return model; chronological split, train-only scaling, early stopping, best-weights restore. Reports MAE, RMSE, directional
accuracy **next to a random-walk baseline**. The 10-step forecast is recursive with an approximate band (validation residual quantiles x sqrt(h)), not a calibrated distribution.

## Data labelling
* **Historical** - fixed closed date range. **Latest available** - newest daily bars the provider returns (end-of-day/delayed, *not real time*).
* **Simulated live** - historical bars revealed progressively and labelled as a simulation. True live streaming is not implemented
  (`MarketDataService.live_stream` raises `LiveStreamUnavailable`); plug a streaming provider into the `MarketDataProvider` interface to add it.

## Known limitations
* Long-only single asset per agent; no shorting, leverage, market impact, partial fills, borrow costs or taxes. Agents are price takers.
* Daily bars only; "daily loss" = per-bar loss. Intraday data/streaming need an external API (Alpaca, Polygon, Binance, ...).
* Fills at next open with fixed bps costs are a simplification; real execution is worse in thin/volatile markets.
* Yahoo data can be adjusted/revised and has gaps; the validator repairs obvious issues but cannot detect all errors.
* PPO on financial data is noisy and prone to overfitting; one seed is not evidence. Use walk-forward, several seeds and assets.
* Calibrated action confidence is not available, so none is shown.
* LSTM daily-price forecasts rarely beat a random walk; use as a diagnostic only.
* Dashboard untested in a live Streamlit (see status table). Streamlit APIs are version-tolerant for `width`/`use_container_width` but unverified.
* Max-Sharpe portfolio weights are in-sample optimised and unstable.
