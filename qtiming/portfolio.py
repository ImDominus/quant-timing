"""Combined portfolio simulator running all nine markets in one account.

- Calendar: the union of the nine markets' trading days. A market that is
  closed is marked at its last close and is not traded.
- Signals: every rebal_every days on the union calendar, computed from every
  market's close through day t. Each market's order executes at that market's
  next trading day's execution price (the open, or the close when the open is
  unreliable). Since day t's US close precedes day t+1's Asian open, no future
  information leaks in.
- A single cash balance is shared: it earns cash_rate while positive and costs
  borrow_rate while negative.
- Target weight per market = (1/N) * that market's signal weight * a portfolio
  scaler, where control(i, equity_history, ctx) sets the scaler from
  information available through day t's close.
- No FX: every market is treated as being in the same currency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .engine import BORROW_RATE, CASH_RATE, COST


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    keys: list
    close: np.ndarray    # (T, N) forward-filled with the last close
    exec_px: np.ndarray  # (T, N) that day's execution price, nan when closed
    trading: np.ndarray  # (T, N) bool


def build_panel(data: dict[str, pd.DataFrame]) -> Panel:
    keys = list(data)
    dates = sorted(set().union(*[d.index for d in data.values()]))
    dates = pd.DatetimeIndex(dates)
    close = pd.DataFrame({k: data[k]["Close"] for k in keys}).reindex(dates)
    trading = close.notna().to_numpy()
    exec_px = pd.DataFrame({k: data[k]["Exec"] for k in keys}).reindex(dates).to_numpy()
    return Panel(dates, keys, close.ffill().to_numpy(), exec_px, trading)


def align(panel: Panel, series: dict[str, pd.Series]) -> np.ndarray:
    """Forward-fill each market's signal, which is indexed on that market's own
    trading days, onto the union calendar."""
    return pd.DataFrame({k: series[k] for k in panel.keys}).reindex(panel.dates).ffill().to_numpy()


@dataclass
class PortResult:
    equity: pd.Series
    gross: pd.Series      # end-of-day gross equity exposure, as a share of equity
    turnover: float


def simulate_portfolio(panel: Panel, sig_w: np.ndarray, start: str, end: str,
                       rebal_every: int = 5, offset: int = 0,
                       control: Callable | None = None, ctx: dict | None = None,
                       cost: float = COST, cash_rate: float = CASH_RATE,
                       borrow_rate: float = BORROW_RATE, max_gross: float = 3.0) -> PortResult:
    d = panel.dates
    p0 = d.searchsorted(pd.Timestamp(start)) - 1
    p_end = d.searchsorted(pd.Timestamp(end), side="right") - 1
    if p0 < 0:
        raise ValueError("need data before start")
    T, N = p_end - p0 + 1, len(panel.keys)
    close = panel.close[p0:p_end + 1]
    exec_px = panel.exec_px[p0:p_end + 1]
    trading = panel.trading[p0:p_end + 1]
    sw = sig_w[p0:p_end + 1]
    dates = d[p0:p_end + 1]
    gaps = np.diff(dates.values).astype("timedelta64[D]").astype(float)
    g_cash = np.concatenate([[1.0], (1 + cash_rate) ** (gaps / 365)])
    g_debt = np.concatenate([[1.0], (1 + borrow_rate) ** (gaps / 365)])

    shares = np.zeros(N)
    last_px = close[0].copy()
    cash = 1.0
    equity = np.zeros(T)
    gross = np.zeros(T)
    equity[0] = 1.0
    pending = np.full(N, np.nan)
    traded = 0.0

    def set_targets(i):
        w = np.nan_to_num(sw[i], nan=0.0) / N
        s = 1.0 if control is None else control(p0 + i, equity[: i + 1], ctx)
        w = w * s
        tot = w.sum()
        if tot > max_gross:
            w = w * max_gross / tot
        return w

    pending[:] = set_targets(0)
    for i in range(1, T):
        cash *= g_cash[i] if cash >= 0 else g_debt[i]
        ruined = False
        # Markets trading today are marked at their execution price; markets
        # that are closed are marked at their last close.
        live = trading[i] & np.isfinite(exec_px[i])
        mark = np.where(live, exec_px[i], last_px)
        for m in range(N):
            if np.isfinite(pending[m]) and live[m]:
                px = exec_px[i, m]
                value = cash + shares @ mark
                if value <= 0:
                    ruined = True
                    break
                delta = pending[m] * value / px - shares[m]
                tv = abs(delta) * px
                cash -= delta * px + tv * cost
                shares[m] += delta
                traded += tv / value
                pending[m] = np.nan
        last_px = close[i]
        eq = cash + shares @ last_px
        if ruined or eq <= 0:
            break  # bankrupt: zero from here on
        equity[i] = eq
        gross[i] = (shares @ last_px) / eq
        if i % rebal_every == offset:
            pending[:] = set_targets(i)

    years = (dates[-1] - dates[0]).days / 365.25
    return PortResult(pd.Series(equity, dates), pd.Series(gross, dates), traded / years)


# ------------------------------------------------- portfolio control rules
def basket_returns(panel: Panel) -> np.ndarray:
    """Daily returns of the equally weighted, unlevered basket. A market that
    is closed contributes zero."""
    c = panel.close
    r = np.zeros_like(c)
    r[1:] = c[1:] / c[:-1] - 1
    r[~panel.trading] = 0.0
    return np.nan_to_num(r).mean(axis=1)


def make_ctx(panel: Panel) -> dict:
    br = pd.Series(basket_returns(panel), panel.dates)
    return {"bvol20": (br.rolling(20).std() * np.sqrt(252)).to_numpy(),
            "bvol60": (br.rolling(60).std() * np.sqrt(252)).to_numpy()}


def ctl_voltarget(target: float, win: int = 60, cap: float = 1.0):
    """Scale the whole book down when basket volatility is above target. It
    never scales up, and never above cap."""
    def f(gi, eq, ctx):
        v = ctx[f"bvol{win}"][gi]
        if not np.isfinite(v) or v <= 0:
            return 1.0
        return min(cap, target / v)
    return f


def ctl_drawdown(levels: tuple, lookback: int = 252):
    """Cut the scaler in steps as the portfolio's own drawdown from its high
    over the last lookback days deepens.
    levels: ((dd1, s1), (dd2, s2), ...) with dd positive,
    for example ((0.10, 0.5), (0.20, 0.25))."""
    def f(gi, eq, ctx):
        e = eq[-lookback:]
        e = e[e > 0]
        if len(e) == 0:
            return 1.0
        dd = 1 - e[-1] / e.max()
        s = 1.0
        for lvl, sc in levels:
            if dd >= lvl:
                s = sc
        return s
    return f


def ctl_both(a, b):
    return lambda gi, eq, ctx: a(gi, eq, ctx) * b(gi, eq, ctx)


# --------------------------------------------------- named control rules
# Drawdown ladders: ((drawdown, scale), ...) with drawdown positive.
DRAWDOWN_LEVELS = {
    "dd_A": ((0.10, 0.5), (0.20, 0.25)),
    "dd_B": ((0.15, 0.5), (0.25, 0.25)),
    "dd_C": ((0.10, 0.75), (0.20, 0.5)),
}


def default_controls() -> dict:
    """The control rules an experiment can select by name.

    `None` means no control at all, which is the benchmark every other entry is
    measured against.
    """
    c = {"none": None}
    for win in (20, 60):
        for tv in (0.12, 0.15, 0.20):
            c[f"vol{win}_{int(tv * 100)}"] = ctl_voltarget(tv, win)
    for k, lv in DRAWDOWN_LEVELS.items():
        c[k] = ctl_drawdown(lv)
    c["vol60_15+dd_B"] = ctl_both(ctl_voltarget(0.15, 60),
                                  ctl_drawdown(DRAWDOWN_LEVELS["dd_B"]))
    return c
