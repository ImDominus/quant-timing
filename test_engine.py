"""엔진 sanity check. python test_engine.py"""
import numpy as np
import pandas as pd

from engine import load_market, metrics, simulate


def synthetic():
    idx = pd.bdate_range("2020-01-01", periods=12)
    close = pd.Series([100, 100, 110, 121, 99, 99, 99, 108.9, 108.9, 108.9, 108.9, 108.9], idx, dtype=float)
    df = pd.DataFrame({"Open": close.shift(1).fillna(100), "Close": close})
    df["Exec"] = df["Open"]
    return df


def main():
    df = synthetic()
    # 1) 100% 보유, 비용·현금 0: 체결 t+1 시가(=전일종가 100) → 최종 108.9/100
    r = simulate(df, pd.Series(1.0, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0, cash_rate=0)
    assert abs(r.equity.iloc[-1] - 1.089) < 1e-9, r.equity.iloc[-1]
    m = metrics(r.equity)
    assert abs(m["mdd"] - (99 / 121 - 1)) < 1e-9, m["mdd"]
    # 2) 비용 0.1%: 진입 비용만큼 감소
    r2 = simulate(df, pd.Series(1.0, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0.001, cash_rate=0)
    assert abs(r2.equity.iloc[-1] - 1.089 / 1.001) < 1e-9, r2.equity.iloc[-1]
    # 3) 0% 보유 + 현금 3%: 달력일 기준 복리
    r3 = simulate(df, pd.Series(0.0, df.index), "2020-01-02", "2020-01-16", 5, cost=0.001, cash_rate=0.03)
    days = (r3.equity.index[-1] - r3.equity.index[0]).days
    assert abs(r3.equity.iloc[-1] - 1.03 ** (days / 365)) < 1e-9
    # 4) 수량 유지: 리밸런싱 없으면 50%로 들어간 뒤 비중이 표류해야 한다
    r4 = simulate(df, pd.Series(0.5, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0, cash_rate=0)
    assert r4.exposure.iloc[3] > 0.5 and r4.n_trades == 1
    # 5) 미래 미사용: t일 신호를 바꿔도 t일 이전 자산곡선은 그대로
    tgt = pd.Series(0.5, df.index)
    a = simulate(df, tgt, "2020-01-02", "2020-01-16", 1, 0, cost=0, cash_rate=0).equity
    tgt2 = tgt.copy(); tgt2.iloc[6] = 1.0
    b = simulate(df, tgt2, "2020-01-02", "2020-01-16", 1, 0, cost=0, cash_rate=0).equity
    d = (a != b)
    assert not d.loc[: df.index[6]].any(), "신호일 종가까지의 자산은 바뀌면 안 됨"
    assert d.loc[df.index[7]], "다음 날 시가 체결 → 그날 종가 자산부터 달라져야 함"
    # 7) 레버리지 2배, 비용·금리 0: 수량 고정 → 2*108.9/100 - 1
    r7 = simulate(df, pd.Series(2.0, df.index), "2020-01-02", "2020-01-16", 10**9,
                  cost=0, cash_rate=0, max_weight=2.0, borrow_rate=0)
    assert abs(r7.equity.iloc[-1] - 1.178) < 1e-9, r7.equity.iloc[-1]
    # 8) 차입이자: 차입금 1.0에 5% 이자가 달력일만큼 붙는다
    r8 = simulate(df, pd.Series(2.0, df.index), "2020-01-02", "2020-01-16", 10**9,
                  cost=0, cash_rate=0, max_weight=2.0, borrow_rate=0.05)
    days = (df.index[-1] - df.index[1]).days
    assert abs(r8.equity.iloc[-1] - (2 * 1.089 - 1.05 ** (days / 365))) < 1e-9
    # 9) max_weight=1 이면 목표 2.0이어도 1.0으로 잘린다
    r9 = simulate(df, pd.Series(2.0, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0, cash_rate=0)
    assert abs(r9.equity.iloc[-1] - 1.089) < 1e-9
    # 10) 파산: 3배에서 -40% → 자산 음수 → 이후 0
    crash = df.copy(); crash.loc[crash.index[5]:, ["Close", "Exec", "Open"]] *= 0.6
    r10 = simulate(crash, pd.Series(3.0, df.index), "2020-01-02", "2020-01-16", 10**9,
                   cost=0, cash_rate=0, max_weight=3.0, borrow_rate=0)
    assert r10.equity.iloc[-1] == 0 and metrics(r10.equity)["mdd"] == -1
    # 6) 실데이터: 시가 불량 구간이 종가로 대체됐는지
    ftse = load_market("ftse100")
    assert (ftse.loc["2015":"2020", "exec_src"] == "close").all()
    sp = load_market("sp500")
    assert (sp.loc["2015":"2020", "exec_src"] == "open").mean() > 0.99
    print("all engine checks passed")


if __name__ == "__main__":
    main()
