"""Signal construction and thresholding.

A signal is a per-date series computed from data through day t's close only.
A threshold turns it into a boolean regime flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT, TRADING_DAYS, Config


def vol_n(close: pd.Series, n: int = 20) -> pd.Series:
    """Realized volatility over n days (stdev of daily log returns,
    annualized). The value on day t uses data through day t's close only."""
    lr = np.log(close).diff()
    return lr.rolling(n, min_periods=n).std() * np.sqrt(TRADING_DAYS)


def bb_width(close: pd.Series, n: int = 40, k: float = 2.0) -> pd.Series:
    """Bollinger band width over n days, as a fraction of the moving average."""
    ma = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std()
    return (2 * k * sd) / ma


def downtrend(close: pd.Series, kind: str) -> pd.Series:
    """Trend filter. "none", "smaN" (close below its N-day average) or
    "mom252" (the trailing 252-day return is negative)."""
    if kind == "none":
        return pd.Series(False, close.index)
    if kind.startswith("sma"):
        n = int(kind[3:])
        return close < close.rolling(n, min_periods=n).mean()
    if kind == "mom252":
        return close / close.shift(252) - 1 < 0
    raise ValueError(kind)


def threshold(sig: pd.Series, mode: str, cfg: Config = DEFAULT) -> pd.Series:
    """The level a signal must reach to count as a high-volatility regime.

    "fixed"     the training period's quantile, held constant afterwards
    "expanding" the quantile of everything seen through day t, once at least
                cfg.min_history days are available
    """
    train_start, train_end = cfg.periods.train
    s = sig[sig.index >= train_start]
    if mode == "fixed":
        thr = s[s.index <= train_end].quantile(cfg.quantile)
        return pd.Series(thr, index=sig.index)
    return s.expanding(min_periods=cfg.min_history).quantile(cfg.quantile).reindex(sig.index)


# Named signals, so an experiment can refer to one by name.
SIGNALS = {
    "vol20": lambda c: vol_n(c, 20),
    "bb40": lambda c: bb_width(c, 40),
}
