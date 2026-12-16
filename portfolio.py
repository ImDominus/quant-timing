"""9개 시장을 한 계좌에서 운용하는 통합 포트폴리오 시뮬레이터.

- 달력: 9개 시장 거래일의 합집합. 휴장 시장은 직전 종가로 평가하고 거래하지 않는다.
- 신호: 합집합 기준 rebal_every일마다, t일까지의 모든 시장 종가로 계산.
  각 시장 주문은 그 시장의 다음 거래일 체결가(시가, 불량이면 종가)로 체결.
  (t일 미국 종가 → t+1일 아시아 시가 순서라 미래 정보는 들어가지 않는다)
- 현금 하나를 공유: 양수면 cash_rate, 음수면 borrow_rate.
- 시장별 목표 비중 = (1/N) × 시장 신호 비중 × 포트폴리오 스케일러.
  스케일러는 control(i, equity_history, ctx) 가 t일 종가까지의 정보로 정한다.
- 환율 미반영(모든 시장을 같은 통화로 간주).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from engine import BORROW_RATE, CASH_RATE, COST


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    keys: list
    close: np.ndarray    # (T, N) 직전 종가로 채움
    exec_px: np.ndarray  # (T, N) 그날 체결가, 휴장이면 nan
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
    """시장별 신호(그 시장 거래일 기준)를 합집합 달력에 맞춰 직전 값으로 채운다."""
    return pd.DataFrame({k: series[k] for k in panel.keys}).reindex(panel.dates).ffill().to_numpy()


@dataclass
class PortResult:
    equity: pd.Series
    gross: pd.Series      # 일말 총 주식 노출 (자산 대비)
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
        raise ValueError("start 이전 데이터 필요")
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
        # 오늘 거래하는 시장은 체결가로, 휴장 시장은 직전 종가로 평가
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
            break  # 파산: 이후 0
        equity[i] = eq
        gross[i] = (shares @ last_px) / eq
        if i % rebal_every == offset:
            pending[:] = set_targets(i)

    years = (dates[-1] - dates[0]).days / 365.25
    return PortResult(pd.Series(equity, dates), pd.Series(gross, dates), traded / years)


# ----------------------------------------------------------------- 포트폴리오 제어 규칙
def basket_returns(panel: Panel) -> np.ndarray:
    """동일가중 무레버리지 바스켓 일간 수익률 (휴장 시장 0)."""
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
    """바스켓 변동성이 목표보다 크면 전체를 줄인다 (늘리지는 않음, cap 이하)."""
    def f(gi, eq, ctx):
        v = ctx[f"bvol{win}"][gi]
        if not np.isfinite(v) or v <= 0:
            return 1.0
        return min(cap, target / v)
    return f


def ctl_drawdown(levels: tuple, lookback: int = 252):
    """포트폴리오 자체의 최근 lookback일 고점 대비 낙폭 단계별로 스케일 축소.
    levels: ((dd1, s1), (dd2, s2), ...) dd는 양수. 예: ((0.10, 0.5), (0.20, 0.25))"""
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
