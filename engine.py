"""주식·현금 비중 조절 백테스트 엔진.

규칙 (인수인계 문서 10절):
- 신호는 t일 종가까지의 데이터로 계산, t+1일 체결가로 체결
  (체결가 = 시가. 단 시가를 믿을 수 없는 시장·연도는 t+1일 종가로 보수적 대체)
- 리밸런싱 사이에는 주식 수량 유지 (비중은 시장 움직임대로 표류)
- 거래비용 편도 0.1%, 초기 진입 비용 포함
- 현금 연 3%, 달력일 기준 복리
- 무차입: 주식 비중 0~100%
- 자산곡선은 진입 전날 종가 시점의 1.0부터 시작 (MDD에 초기 1.0 포함)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_data import DATA_DIR, MARKETS

CASH_RATE = 0.03
BORROW_RATE = 0.05  # 차입금리 (문서 6.5절 가정)
COST = 0.001
TRADING_DAYS = 252
# 시가 의심 판정: 그 해 시가=전일종가 또는 시가=종가 비율이 이 값을 넘으면 그 해는 종가 체결
BAD_OPEN_RATIO = 0.2


# ----------------------------------------------------------------- 데이터
def load_market(key: str, exec_mode: str = "auto") -> pd.DataFrame:
    """OHLCV + Exec(t일에 체결할 때 쓰는 가격) + exec_src 컬럼.

    exec_mode: "auto" = 시가 신뢰 가능하면 시가, 아니면 종가 / "close" = 항상 종가
    """
    df = pd.read_csv(DATA_DIR / f"{key}.csv", index_col=0, parse_dates=True)
    df = df[df["Close"].notna() & (df["Close"] > 0)].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.loc[df["Volume"] <= 0, "Volume"] = np.nan

    prev_close = df["Close"].shift(1)
    yr = df.index.year
    eq_prev = (df["Open"] == prev_close).groupby(yr).transform("mean")
    eq_close = (df["Open"] == df["Close"]).groupby(yr).transform("mean")
    bad_year = (eq_prev > BAD_OPEN_RATIO) | (eq_close > BAD_OPEN_RATIO)
    bad_row = df["Open"].isna() | (df["Open"] <= 0)

    use_open = (~bad_year) & (~bad_row)
    if exec_mode == "close":
        use_open[:] = False
    df["Exec"] = np.where(use_open, df["Open"], df["Close"])
    df["exec_src"] = np.where(use_open, "open", "close")
    return df


def load_all(exec_mode: str = "auto") -> dict[str, pd.DataFrame]:
    return {k: load_market(k, exec_mode) for k in MARKETS}


# ----------------------------------------------------------------- 팩터
def vol_n(close: pd.Series, n: int = 20) -> pd.Series:
    """n일 실현 변동성 (일간 로그수익률 표준편차, 연율화). t일 값은 t일 종가까지만 사용."""
    lr = np.log(close).diff()
    return lr.rolling(n, min_periods=n).std() * np.sqrt(TRADING_DAYS)


def bb_width(close: pd.Series, n: int = 40, k: float = 2.0) -> pd.Series:
    ma = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std()
    return (2 * k * sd) / ma


# ----------------------------------------------------------------- 시뮬레이터
@dataclass
class SimResult:
    equity: pd.Series      # 진입 전날 1.0 포함
    exposure: pd.Series    # 일말 주식 비중
    turnover: float        # 연간 회전율 (매매대금/자산 합 ÷ 연수)
    n_trades: int


def simulate(df: pd.DataFrame, target: pd.Series, start: str, end: str,
             rebal_every: int = 5, offset: int = 0,
             cost: float = COST, cash_rate: float = CASH_RATE,
             max_weight: float = 1.0, borrow_rate: float = BORROW_RATE) -> SimResult:
    """target: 날짜별 목표 주식 비중(t일 종가 기준 신호). 신호일에만 읽는다.

    p0 = start 이전 마지막 거래일. p0 종가 시점 자산 1.0(전액 현금), p0 신호로 p0+1일 진입.
    이후 i>0 이고 i % rebal_every == offset 인 날(i는 p0부터의 거래일 순번)이 신호일.

    max_weight > 1 이면 차입 허용: 현금이 음수인 동안 borrow_rate로 이자가 붙는다.
    리밸런싱 사이엔 수량 유지라 하락 시 실제 레버리지는 목표보다 커진다(증거금 계좌와 동일).
    자산이 0 이하가 되면 파산으로 보고 이후 0으로 고정한다.
    """
    idx = df.index
    p0 = idx.searchsorted(pd.Timestamp(start)) - 1
    if p0 < 0:
        raise ValueError("start 이전 데이터가 필요하다 (신호 계산용)")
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
    pending = tgt[0] if np.isfinite(tgt[0]) else np.nan  # p0 신호 → 다음 날 체결

    for i in range(1, n):
        cash *= cash_growth[i] if cash >= 0 else debt_growth[i]
        if np.isfinite(pending):
            px = px_exec[i]
            value = shares * px + cash
            if value <= 0:
                break  # 파산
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
            break  # 파산: 이후 equity/expo는 0
        equity[i] = eq
        expo[i] = shares * close[i] / eq
        if i % rebal_every == offset and np.isfinite(tgt[i]):
            pending = tgt[i]

    years = (dates[-1] - dates[0]).days / 365.25
    return SimResult(pd.Series(equity, dates), pd.Series(expo, dates),
                     traded_value / years if years > 0 else np.nan, n_trades)


# ----------------------------------------------------------------- 지표
def metrics(eq: pd.Series, cash_rate: float = CASH_RATE) -> dict:
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / years) - 1
    mdd = float((eq / eq.cummax() - 1).min())
    r = eq.pct_change().dropna()
    rf = (1 + cash_rate) ** (1 / TRADING_DAYS) - 1
    sharpe = float((r.mean() - rf) / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else np.nan
    return {"cagr": cagr, "mdd": mdd, "sharpe": sharpe,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan, "years": years}


def combine_equal_weight(equities: dict[str, pd.Series]) -> pd.Series:
    """시장별 자산곡선을 일별 동일가중 리밸런싱 포트폴리오로 합친다.
    로컬통화 수익률 그대로 사용(환율 미반영). 휴장일은 수익률 0."""
    rets = pd.DataFrame({k: v.pct_change() for k, v in equities.items()})
    rets = rets.iloc[1:].fillna(0.0)
    port = (1 + rets.mean(axis=1)).cumprod()
    first = min(v.index[0] for v in equities.values())
    return pd.concat([pd.Series([1.0], [first]), port])
