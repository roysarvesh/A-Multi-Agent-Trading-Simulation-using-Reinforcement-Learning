Legacy PPO models from the original project (observation = 6 raw, un-normalised features:
[balance, holdings, Close, RSI, SMA_20, MACD]).

They are INCOMPATIBLE with the upgraded environment (different observation space and reward) and, more
importantly, were trained against a reward that was identically zero (see README "Original bugs"), so they
carry no learned trading skill. They are kept only for reference. Retrain with `python -m agents.training`.
