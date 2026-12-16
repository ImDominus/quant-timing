"""기준 전략 재현: 고변동성 구간에서 주식 비중 확대.

평상시 주식 50%. 신호값(20일 변동성 or BB40 폭)이 임계값(상위 20%) 이상이면 75% 또는 100%.
5거래일마다 신호 갱신, 리밸런싱 시작일 5가지(offset 0~4) 평균.

임계값:
  fixed     = 학습구간(2000~2014, 데이터 시작이 늦으면 그때부터) 분포의 80% 분위수 고정
  expanding = t일까지의 모든 과거(2000~) 분포의 80% 분위수 (최소 3년치)

비교:
  지수 100% 보유(초기 진입 비용 포함), 주식 50% 고정,
  동일 평균 노출도 고정 비중(전략의 실현 평균 비중으로 같은 주기 리밸런싱) → Timing Alpha

  python baseline.py                # 체결가 auto (시가, 시가 불량 구간은 종가)
  python baseline.py --exec close   # 전 시장 익일 종가 체결 (강건성 점검)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine import (bb_width, combine_equal_weight, load_all, metrics, simulate,
                    vol_n)
from fetch_data import MARKETS

OUT = Path(__file__).resolve().parent / "results"
TRAIN = ("2000-01-01", "2014-12-31")
SEGMENTS = {"dev": ("2015-01-01", "2021-12-31"), "val": ("2022-01-01", None)}
OFFSETS = range(5)
REBAL = 5
Q = 0.8
MDD_LIMITS = (0.20, 0.25, 0.30, 0.40)

SIGNALS = {"vol20": lambda c: vol_n(c, 20), "bb40": lambda c: bb_width(c, 40)}
HIGH_W = (0.75, 1.0)
BASE_W = 0.5


def threshold(sig: pd.Series, mode: str) -> pd.Series:
    s = sig[sig.index >= TRAIN[0]]
    if mode == "fixed":
        thr = s[s.index <= TRAIN[1]].quantile(Q)
        return pd.Series(thr, index=sig.index)
    return s.expanding(min_periods=750).quantile(Q).reindex(sig.index)


def run(exec_mode: str) -> None:
    OUT.mkdir(exist_ok=True)
    data = load_all(exec_mode)
    common_end = min(d.index[-1] for d in data.values())
    print(f"공통 종료일: {common_end.date()}  체결가 모드: {exec_mode}")

    for key, df in data.items():
        for seg, (s, e) in SEGMENTS.items():
            e = e or common_end
            m = (df.index >= s) & (df.index <= e)
            share = (df.loc[m, "exec_src"] == "open").mean()
            print(f"  {key:10s} {seg}: 시가 체결 비율 {share:5.1%}")

    rows = []
    eq_store = {}  # (seg, strategy, offset) -> {market: equity}
    for key, df in data.items():
        print(f"[{key}] 학습 시작 {max(df.index[0], pd.Timestamp(TRAIN[0])).date()}", flush=True)
        close = df["Close"]
        strategies = {}
        for sname, f in SIGNALS.items():
            sig = f(close)
            for tmode in ("fixed", "expanding"):
                thr = threshold(sig, tmode)
                hi = (sig >= thr) & sig.notna() & thr.notna()
                for hw in HIGH_W:
                    tgt = pd.Series(np.where(hi, hw, BASE_W), index=df.index)
                    strategies[f"{sname}_{tmode}_50to{int(hw * 100)}"] = tgt

        for seg, (s, e) in SEGMENTS.items():
            e = e or common_end
            bh = simulate(df, pd.Series(1.0, df.index), s, e, rebal_every=10**9)
            bh_m = metrics(bh.equity)
            for off in OFFSETS:
                eq_store.setdefault((seg, "index_100", off), {})[key] = bh.equity
            f50 = [simulate(df, pd.Series(BASE_W, df.index), s, e, REBAL, off) for off in OFFSETS]
            for off, r in zip(OFFSETS, f50):
                eq_store.setdefault((seg, "fixed_50", off), {})[key] = r.equity
            rows.append(_row(key, seg, "index_100", [bh] * 5, bh_m, None))
            rows.append(_row(key, seg, "fixed_50", f50, bh_m, None))

            for name, tgt in strategies.items():
                res, alpha_ref = [], []
                for off in OFFSETS:
                    r = simulate(df, tgt, s, e, REBAL, off)
                    avg_expo = float(r.exposure.iloc[1:].mean())
                    fx = simulate(df, pd.Series(avg_expo, df.index), s, e, REBAL, off)
                    res.append(r)
                    alpha_ref.append(fx)
                    eq_store.setdefault((seg, name, off), {})[key] = r.equity
                rows.append(_row(key, seg, name, res, bh_m, alpha_ref))

    by_mkt = pd.DataFrame(rows)
    by_mkt.to_csv(OUT / f"baseline_by_market_{exec_mode}.csv", index=False)

    # 글로벌 통합 포트폴리오 (시장 동일가중, 로컬통화)
    port = {}
    for (seg, name, off), eqs in eq_store.items():
        port.setdefault((seg, name), []).append(metrics(combine_equal_weight(eqs)))
    port_df = pd.DataFrame([
        {"segment": seg, "strategy": name,
         "port_cagr": np.mean([m["cagr"] for m in ms]),
         "port_mdd": np.mean([m["mdd"] for m in ms])}
        for (seg, name), ms in port.items()])

    summ = summarize(by_mkt).merge(port_df, on=["segment", "strategy"], how="left")
    bh_port = port_df[port_df["strategy"] == "index_100"].set_index("segment")["port_cagr"]
    summ["port_excess"] = summ["port_cagr"] - summ["segment"].map(bh_port)
    summ.to_csv(OUT / f"baseline_summary_{exec_mode}.csv", index=False)
    print_summary(summ)


def _row(key, seg, name, res, bh_m, alpha_ref):
    ms = [metrics(r.equity) for r in res]
    row = {
        "market": key, "segment": seg, "strategy": name,
        "cagr": np.mean([m["cagr"] for m in ms]),
        "cagr_min": np.min([m["cagr"] for m in ms]),
        "cagr_max": np.max([m["cagr"] for m in ms]),
        "mdd": np.mean([m["mdd"] for m in ms]),
        "mdd_worst_offset": np.min([m["mdd"] for m in ms]),
        "sharpe": np.mean([m["sharpe"] for m in ms]),
        "calmar": np.mean([m["calmar"] for m in ms]),
        "index_cagr": bh_m["cagr"],
        "index_mdd": bh_m["mdd"],
        "avg_exposure": np.mean([r.exposure.iloc[1:].mean() for r in res]),
        "turnover": np.mean([r.turnover for r in res]),
    }
    row["excess"] = row["cagr"] - row["index_cagr"]
    if alpha_ref is not None:
        fx = [metrics(r.equity)["cagr"] for r in alpha_ref]
        row["fixed_same_expo_cagr"] = np.mean(fx)
        row["timing_alpha"] = row["cagr"] - row["fixed_same_expo_cagr"]
    return row


def summarize(by_mkt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (seg, name), g in by_mkt.groupby(["segment", "strategy"], sort=False):
        r = {"segment": seg, "strategy": name, "n_markets": len(g),
             "avg_cagr": g["cagr"].mean(), "avg_index_cagr": g["index_cagr"].mean(),
             "avg_excess": g["excess"].mean(), "avg_mdd": g["mdd"].mean(),
             "worst_mdd": g["mdd_worst_offset"].min(),
             "avg_sharpe": g["sharpe"].mean(), "avg_exposure": g["avg_exposure"].mean(),
             "avg_turnover": g["turnover"].mean(),
             "n_excess_pos": int((g["excess"] > 0).sum()),
             "n_excess_4pp": int((g["excess"] >= 0.04).sum())}
        if "timing_alpha" in g and g["timing_alpha"].notna().any():
            r["avg_timing_alpha"] = g["timing_alpha"].mean()
            r["n_alpha_pos"] = int((g["timing_alpha"] > 0).sum())
        for lim in MDD_LIMITS:
            r[f"n_mdd_le_{int(lim * 100)}"] = int((g["mdd_worst_offset"] >= -lim).sum())
        out.append(r)
    return pd.DataFrame(out)


def print_summary(summ: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["strategy", "avg_cagr", "avg_index_cagr", "avg_excess", "avg_timing_alpha",
            "n_alpha_pos", "n_excess_pos", "avg_mdd", "worst_mdd", "n_mdd_le_30",
            "avg_exposure", "avg_turnover", "port_cagr", "port_mdd", "port_excess"]
    for seg in SEGMENTS:
        s = summ[summ["segment"] == seg][cols].copy()
        for c in ["avg_cagr", "avg_index_cagr", "avg_excess", "avg_timing_alpha", "avg_mdd",
                  "worst_mdd", "avg_exposure", "port_cagr", "port_mdd", "port_excess"]:
            s[c] = (s[c] * 100).round(2)
        s["avg_turnover"] = s["avg_turnover"].round(2)
        print(f"\n===== {seg} (단위 %, 9개 시장 평균; port=동일가중 통합) =====")
        print(s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", dest="exec_mode", default="auto", choices=["auto", "close"])
    run(ap.parse_args().exec_mode)
