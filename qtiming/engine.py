"""Single-market backtest engine.

What it models:
- Signals are computed from data through day t's close and executed at day
  t+1's execution price (the open; for markets and years where the open cannot
  be trusted, it conservatively falls back to day t+1's close)
- Share counts are held between rebalances, so weights drift with the market
- Transaction cost of 0.1% one way, including the initial entry
- Cash earns 3% a year, compounded on calendar days
- Without leverage the equity weight stays within 0-100%
- The equity curve starts at 1.0 on the close before entry, so the initial 1.0
  is included in the drawdown calculation

Defaults come from `config.DEFAULT`; pass explicit arguments to override them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEFAULT, TRADING_DAYS

CASH_RATE = DEFAULT.costs.cash_rate
BORROW_RATE = DEFAULT.costs.borrow_rate
COST = DEFAULT.costs.one_way


@dataclass
class SimResult:
    equity: pd.Series      # includes the 1.0 on the day before entry
    exposure: pd.Series    # end-of-day equity weight
    turnover: float        # annual turnover (traded value / equity, per year)
    n_trades: int


def simulate(df: pd.DataFrame, target: pd.Series, start: str, end: str,
             rebal_every: int = 5, offset: int = 0,
             cost: float = COST, cash_rate: float = CASH_RATE,
             max_weight: float = 1.0, borrow_rate: float = BORROW_RATE) -> SimResult:
    """target: the desired equity weight per date, signalled on day t's close.
    It is only read on signal days.

    p0 is the last trading day before start. Equity is 1.0 (all cash) as of
    p0's close, and p0's signal is executed on day p0+1. After that, a day is a
    signal day when i > 0 and i % rebal_every == offset, where i counts trading
    days from p0.

    With max_weight > 1, borrowing is allowed: while cash is negative it
    accrues interest at borrow_rate. Share counts are held between rebalances,
    so a drawdown pushes realized leverage above target, exactly as in a margin
    account. Once equity reaches zero the account is treated as bankrupt and
    stays at zero.
    """
    idx = df.index
    p0 = idx.searchsorted(pd.Timestamp(start)) - 1
    if p0 < 0:
        raise ValueError("need data before start (to compute signals)")
    p_end = idx.searchsorted(pd.Timestamp(end), side="right") - 1
    sl = slice(p0, p_end + 1)
    dates = idx[sl]
    close = df["Close"].to_numpy()[sl]
    px_exec = df["Exec"].to_numpy()[sl]
    tgt = target.reindex(idx).to_numpy()[sl]
    n = len(dates)

    gap_days = np.diff(dates.values).astype("timedelta64[D]").astype(float)
    cash_growth = np.concatenate([[1.0], (1 + cash_rate) ** (gap_days / 365.0)])
    debt_growth = np.concatenate([[1.0], (1 + borrow_rate) ** (gap_days / 365.0)])

    shares, cash = 0.0, 1.0
    equity = np.zeros(n)
    expo = np.zeros(n)
    equity[0], expo[0] = 1.0, 0.0
    traded_value = 0.0
    n_trades = 0
    pending = tgt[0] if np.isfinite(tgt[0]) else np.nan  # p0 signal, executed next day

    for i in range(1, n):
        cash *= cash_growth[i] if cash >= 0 else debt_growth[i]
        if np.isfinite(pending):
            px = px_exec[i]
            value = shares * px + cash
            if value <= 0:
                break  # bankrupt
            w = min(max(pending, 0.0), max_weight)
            delta = w * value / px - shares
            if w <= 1.0 and delta > 0 and cash < delta * px * (1 + cost):
                delta = max(cash, 0.0) / (px * (1 + cost))
            if abs(delta) > 1e-12:
                trade_val = abs(delta) * px
                cash -= delta * px + trade_val * cost
                shares += delta
                traded_value += trade_val / value
                n_trades += 1
            pending = np.nan
        eq = shares * close[i] + cash
        if eq <= 0:
            break  # bankrupt: equity and exposure stay 0 from here
        equity[i] = eq
        expo[i] = shares * close[i] / eq
        if i % rebal_every == offset and np.isfinite(tgt[i]):
            pending = tgt[i]

    years = (dates[-1] - dates[0]).days / 365.25
    return SimResult(pd.Series(equity, dates), pd.Series(expo, dates),
                     traded_value / years if years > 0 else np.nan, n_trades)


def metrics(eq: pd.Series, cash_rate: float = CASH_RATE) -> dict:
    """CAGR, max drawdown, Sharpe and Calmar for one equity curve."""
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    r = eq.pct_change().dropna()
    rf = (1 + cash_rate) ** (1 / TRADING_DAYS) - 1
    sharpe = float((r.mean() - rf) / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else np.nan
    return {"cagr": cagr, "mdd": mdd, "sharpe": sharpe,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan, "years": years}


def combine_equal_weight(equities: dict[str, pd.Series]) -> pd.Series:
    """Combine per-market equity curves into a portfolio rebalanced to equal
    weights daily. Local-currency returns are used as is (no FX), and market
    holidays count as a zero return.

    This is an approximation: it compounds per-market curves rather than
    running one account. `portfolio.simulate_portfolio` does the real thing.
    """
    rets = pd.DataFrame({k: v.pct_change() for k, v in equities.items()})
    rets = rets.iloc[1:].fillna(0.0)
    port = (1 + rets.mean(axis=1)).cumprod()
    first = min(v.index[0] for v in equities.values())
    return pd.concat([pd.Series([1.0], [first]), port])
