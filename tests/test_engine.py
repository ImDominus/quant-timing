"""Engine sanity checks. Run with: python -m qtiming test"""
import numpy as np
import pandas as pd

from qtiming.data import load_market
from qtiming.engine import metrics, simulate


def synthetic():
    idx = pd.bdate_range("2020-01-01", periods=12)
    close = pd.Series([100, 100, 110, 121, 99, 99, 99, 108.9, 108.9, 108.9, 108.9, 108.9], idx, dtype=float)
    df = pd.DataFrame({"Open": close.shift(1).fillna(100), "Close": close})
    df["Exec"] = df["Open"]
    return df


def main():
    df = synthetic()
    # 1) 100% held, no cost, no cash rate: executes at t+1 open (= prev close 100) -> 108.9/100
    r = simulate(df, pd.Series(1.0, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0, cash_rate=0)
    assert abs(r.equity.iloc[-1] - 1.089) < 1e-9, r.equity.iloc[-1]
    m = metrics(r.equity)
    assert abs(m["mdd"] - (99 / 121 - 1)) < 1e-9, m["mdd"]
    # 2) cost 0.1%: equity falls by the entry cost
    r2 = simulate(df, pd.Series(1.0, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0.001, cash_rate=0)
    assert abs(r2.equity.iloc[-1] - 1.089 / 1.001) < 1e-9, r2.equity.iloc[-1]
    # 3) 0% held plus 3% cash: compounded on calendar days
    r3 = simulate(df, pd.Series(0.0, df.index), "2020-01-02", "2020-01-16", 5, cost=0.001, cash_rate=0.03)
    days = (r3.equity.index[-1] - r3.equity.index[0]).days
    assert abs(r3.equity.iloc[-1] - 1.03 ** (days / 365)) < 1e-9
    # 4) share counts held: with no rebalancing, a 50% entry must drift afterwards
    r4 = simulate(df, pd.Series(0.5, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0, cash_rate=0)
    assert r4.exposure.iloc[3] > 0.5 and r4.n_trades == 1
    # 5) no look-ahead: changing day t’s signal leaves the curve before day t untouched
    tgt = pd.Series(0.5, df.index)
    a = simulate(df, tgt, "2020-01-02", "2020-01-16", 1, 0, cost=0, cash_rate=0).equity
    tgt2 = tgt.copy(); tgt2.iloc[6] = 1.0
    b = simulate(df, tgt2, "2020-01-02", "2020-01-16", 1, 0, cost=0, cash_rate=0).equity
    d = (a != b)
    assert not d.loc[: df.index[6]].any(), "equity through the signal day close must not change"
    assert d.loc[df.index[7]], "executing at the next open must change equity from that close on"
    # 7) 2x leverage, no cost, no rates: shares fixed -> 2*108.9/100 - 1
    r7 = simulate(df, pd.Series(2.0, df.index), "2020-01-02", "2020-01-16", 10**9,
                  cost=0, cash_rate=0, max_weight=2.0, borrow_rate=0)
    assert abs(r7.equity.iloc[-1] - 1.178) < 1e-9, r7.equity.iloc[-1]
    # 8) borrowing interest: 5% a year accrues on a loan of 1.0 over calendar days
    r8 = simulate(df, pd.Series(2.0, df.index), "2020-01-02", "2020-01-16", 10**9,
                  cost=0, cash_rate=0, max_weight=2.0, borrow_rate=0.05)
    days = (df.index[-1] - df.index[1]).days
    assert abs(r8.equity.iloc[-1] - (2 * 1.089 - 1.05 ** (days / 365))) < 1e-9
    # 9) with max_weight=1, a target of 2.0 is clipped to 1.0
    r9 = simulate(df, pd.Series(2.0, df.index), "2020-01-02", "2020-01-16", 10**9, cost=0, cash_rate=0)
    assert abs(r9.equity.iloc[-1] - 1.089) < 1e-9
    # 10) bankruptcy: -40% at 3x drives equity negative, and it stays 0 after that
    crash = df.copy(); crash.loc[crash.index[5]:, ["Close", "Exec", "Open"]] *= 0.6
    r10 = simulate(crash, pd.Series(3.0, df.index), "2020-01-02", "2020-01-16", 10**9,
                   cost=0, cash_rate=0, max_weight=3.0, borrow_rate=0)
    assert r10.equity.iloc[-1] == 0 and metrics(r10.equity)["mdd"] == -1
    # 6) real data: check that unreliable-open spans fall back to the close
    ftse = load_market("ftse100")
    assert (ftse.loc["2015":"2020", "exec_src"] == "close").all()
    sp = load_market("sp500")
    assert (sp.loc["2015":"2020", "exec_src"] == "open").mean() > 0.99
    print("all engine checks passed")


def test_engine():
    """pytest entry point; `main` is what the CLI calls."""
    main()


if __name__ == "__main__":
    main()
