"""LSTM return forecaster (PyTorch). NOT TESTED in the authoring sandbox (no torch available there);
the leakage-critical logic it relies on lives in ``forecast_utils`` and IS unit-tested.

Design
------
* Univariate: predicts the next-bar log return from the previous ``seq_len`` returns (standardised with
  TRAIN statistics only). Predicted *price* = previous actual close x exp(predicted return) - a one-step-ahead
  forecast, evaluated on the held-out test split.
* Chronological train / validation / test; early stopping on validation loss; best weights restored.
* The multi-step forecast is recursive and its band is an *approximation* (empirical 1-step validation
  residual quantiles scaled by sqrt(horizon)). It is not a calibrated predictive distribution.
* Daily returns are close to unpredictable. Always compare with ``baseline`` (random walk): a model that does
  not beat it adds nothing, however plausible the chart looks. Forecasts are not guaranteed future prices.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from config import LSTMConfig
from forecasting.forecast_utils import (fit_scaler, horizon_interval, log_returns, make_windows, naive_baseline,
                                        price_metrics, residual_interval, split_targets)

log = logging.getLogger(__name__)

DISCLAIMER = ("Model output, not a guarantee. One-step predictions are evaluated on unseen test data; the multi-step "
              "forecast is recursive with an approximate uncertainty band.")


@dataclass
class ForecastResult:
    test_dates: pd.DatetimeIndex
    test_actual: np.ndarray
    test_predicted: np.ndarray
    test_error: np.ndarray
    metrics: Dict[str, float]
    baseline: Dict[str, float]
    future_dates: pd.DatetimeIndex
    future_mean: np.ndarray
    future_lo: np.ndarray
    future_hi: np.ndarray
    history: List[dict]
    epochs_run: int
    best_epoch: int
    config: LSTMConfig
    disclaimer: str = DISCLAIMER
    beats_baseline: bool = False


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError as exc:
        raise ImportError("PyTorch is required for the LSTM forecaster: pip install torch") from exc


def train_and_forecast(close: pd.Series, cfg: Optional[LSTMConfig] = None, horizon: Optional[int] = None,
                       freq: str = "B", progress: Optional[Callable[[int, float, float], None]] = None) -> ForecastResult:
    torch, nn = _require_torch()
    cfg = cfg or LSTMConfig()
    horizon = horizon or cfg.horizon
    close = close.dropna()
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    r = log_returns(close).to_numpy()
    sp = split_targets(len(r), cfg.seq_len)
    mu, sd = fit_scaler(r[sp.train])                         # TRAIN statistics only
    z = (r - mu) / sd
    z[0] = 0.0                                               # row 0 has no return; never used as a target

    Xtr, ytr = make_windows(z, sp.train, cfg.seq_len)
    Xva, yva = make_windows(z, sp.val, cfg.seq_len)
    Xte, yte = make_windows(z, sp.test, cfg.seq_len)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, cfg.hidden_size, cfg.num_layers, batch_first=True,
                                dropout=cfg.dropout if cfg.num_layers > 1 else 0.0)
            self.head = nn.Linear(cfg.hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()
    T = lambda a: torch.from_numpy(a)
    Xtr_t, ytr_t, Xva_t, yva_t = T(Xtr), T(ytr), T(Xva), T(yva)

    best_loss, best_state, best_epoch, bad = np.inf, None, 0, 0
    history: List[dict] = []
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        perm = rng.permutation(len(Xtr_t))                  # shuffling WITHIN the train split only
        run = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            idx = torch.from_numpy(perm[i:i + cfg.batch_size])
            opt.zero_grad()
            loss = loss_fn(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            val_loss = loss_fn(net(Xva_t), yva_t).item()
        tr_loss = run / len(perm)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
        if progress:
            progress(epoch, tr_loss, val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:                         # early stopping
                break
    net.load_state_dict(best_state)
    net.eval()

    with torch.no_grad():
        pred_te = net(T(Xte)).numpy() * sd + mu             # back to log-return units
        pred_va = net(Xva_t).numpy() * sd + mu
    prices = close.to_numpy()
    prev_te = prices[sp.test - 1]
    actual_te = prices[sp.test]
    predicted_te = prev_te * np.exp(pred_te)
    metrics = price_metrics(actual_te, predicted_te, prev_te)
    baseline = naive_baseline(actual_te, prev_te)

    # approximate interval from VALIDATION residuals (returns)
    res_val = r[sp.val] - pred_va
    lo_q, hi_q = residual_interval(res_val, 0.8)

    # recursive multi-step forecast from the last seq_len actual returns
    seq = list(z[-cfg.seq_len:])
    mean_ret = []
    with torch.no_grad():
        for _ in range(horizon):
            x = torch.tensor(np.array(seq[-cfg.seq_len:], dtype=np.float32)[None, :, None])
            p = float(net(x).item())
            mean_ret.append(p * sd + mu)
            seq.append(p)
    mid, lo, hi = horizon_interval(float(prices[-1]), np.array(mean_ret), lo_q, hi_q)
    future_dates = pd.date_range(close.index[-1], periods=horizon + 1, freq=freq)[1:]

    return ForecastResult(test_dates=close.index[sp.test], test_actual=actual_te, test_predicted=predicted_te,
                          test_error=predicted_te - actual_te, metrics=metrics, baseline=baseline,
                          future_dates=future_dates, future_mean=mid, future_lo=lo, future_hi=hi, history=history,
                          epochs_run=len(history), best_epoch=best_epoch, config=cfg,
                          beats_baseline=metrics["mae"] < baseline["mae"])
