"""실험 4: 레버리지 허용 — MDD를 내주고 CAGR을 살 수 있는가.

후보
  const_L     : 상시 L배 (5일마다 L로 리밸런싱). 타이밍 없는 순수 레버리지 기준선
  vt_B_H      : 평상시 B배, 고변동성(vol20 ≥ 학습구간 80% 분위수)이면 H배
  vt_B_H_trL  : 위 + 하락추세(종가<SMA200)이고 고변동성 아니면 L배로 축소

차입금리: 5% (문서 가정, 증권사 신용 수준) / 3.5% (선물 내재 조달비용 근사)
Timing Alpha: 같은 평균 노출의 상시 레버리지 대비 CAGR 차이

선정 규칙: 개발 구간(2015~2021)에서 MDD 제한(시장별 최악 offset MDD)을
9개 중 8개 이상 시장이 지키는 후보 중 평균 초과 CAGR 최대 → 그 후보의 검증 구간 성과 보고.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import SEGMENTS, threshold
from engine import combine_equal_weight, load_all, metrics, simulate, vol_n

OUT = Path(__file__).resolve().parent / "results"
OFFSETS = range(5)
RATES = (0.05, 0.035)
MDD_LIMITS = (0.20, 0.25, 0.30, 0.40, 0.50)
CONST_L = (1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0)
BASES = (1.0, 1.1, 1.2, 1.3)
HIGHS = (1.3, 1.5, 1.7, 2.0)
TREND_LOWS = (0.5, 1.0)


def configs():
    for L in CONST_L:
        yield f"const_{L:.1f}", dict(base=L, high=L, low=None)
    for B, H in itertools.product(BASES, HIGHS):
        if H <= B:
            continue
        yield f"vt_{B:.1f}_{H:.1f}", dict(base=B, high=H, low=None)
        for lo in TREND_LOWS:
            if lo < B:
                yield f"vt_{B:.1f}_{H:.1f}_tr{lo:.1f}", dict(base=B, high=H, low=lo)


def target(close, hi, down, cfg):
    w = np.where(hi, cfg["high"], cfg["base"])
    if cfg["low"] is not None:
        w = np.where(down & ~hi, cfg["low"], w)
    return pd.Series(w, close.index)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load_all("auto")
    common_end = min(d.index[-1] for d in data.values())
    cfgs = list(configs())
    print(f"후보 {len(cfgs)}개 × 차입금리 {len(RATES)}개", flush=True)

    rows, port_eq = [], {}
    for key, df in data.items():
        close = df["Close"]
        sig = vol_n(close, 20)
        hi = ((sig >= threshold(sig, "fixed")) & sig.notna()).to_numpy()
        sma = close.rolling(200, min_periods=200).mean()
        down = (close < sma).to_numpy()
        for seg, (s, e) in SEGMENTS.items():
            e = e or common_end
            bh = simulate(df, pd.Series(1.0, df.index), s, e, rebal_every=10**9)
            bh_m = metrics(bh.equity)
            for rate in RATES:
                port_eq.setdefault((seg, rate, "index_100"), {})[key] = bh.equity
                for name, cfg in cfgs:
                    tgt = target(close, hi, down, cfg)
                    maxw = max(cfg["high"], cfg["base"], 1.0)
                    ms, ex, alpha = [], [], []
                    for off in OFFSETS:
                        r = simulate(df, tgt, s, e, 5, off, max_weight=maxw, borrow_rate=rate)
                        m = metrics(r.equity)
                        ms.append(m)
                        ae = float(r.exposure.iloc[1:].mean())
                        ex.append(ae)
                        if not name.startswith("const"):
                            fx = simulate(df, pd.Series(ae, df.index), s, e, 5, off,
                                          max_weight=max(ae, 1.0), borrow_rate=rate)
                            alpha.append(m["cagr"] - metrics(fx.equity)["cagr"])
                        if off == 0:
                            port_eq.setdefault((seg, rate, name), {})[key] = r.equity
                    rows.append({"market": key, "segment": seg, "borrow": rate, "strategy": name,
                                 "cagr": np.mean([m["cagr"] for m in ms]),
                                 "mdd": np.min([m["mdd"] for m in ms]),
                                 "sharpe": np.mean([m["sharpe"] for m in ms]),
                                 "index_cagr": bh_m["cagr"], "index_mdd": bh_m["mdd"],
                                 "avg_exposure": np.mean(ex),
                                 "timing_alpha": np.mean(alpha) if alpha else np.nan})
        print(f"  {key} 완료", flush=True)

    d = pd.DataFrame(rows)
    d["excess"] = d["cagr"] - d["index_cagr"]
    d.to_csv(OUT / "exp04_by_market.csv", index=False)

    port = {k: metrics(combine_equal_weight(v)) for k, v in port_eq.items()}
    agg = {"avg_excess": ("excess", "mean"),
           "n_pos": ("excess", lambda x: int((x > 0).sum())),
           "n_4pp": ("excess", lambda x: int((x >= 0.04).sum())),
           "avg_alpha": ("timing_alpha", "mean"),
           "avg_mdd": ("mdd", "mean"), "worst_mdd": ("mdd", "min"),
           "avg_sharpe": ("sharpe", "mean"), "avg_expo": ("avg_exposure", "mean")}
    for lim in MDD_LIMITS:
        agg[f"n_mdd{int(lim*100)}"] = ("mdd", lambda x, lim=lim: int((x >= -lim).sum()))
    s = d.groupby(["segment", "borrow", "strategy"]).agg(**agg).reset_index()
    s["port_excess"] = [port[(r.segment, r.borrow, r.strategy)]["cagr"]
                        - port[(r.segment, r.borrow, "index_100")]["cagr"] for r in s.itertuples()]
    s["port_mdd"] = [port[(r.segment, r.borrow, r.strategy)]["mdd"] for r in s.itertuples()]
    s.to_csv(OUT / "exp04_summary.csv", index=False)
    report(s)


def fmt(df):
    df = df.copy()
    for c in ["avg_excess", "avg_alpha", "avg_mdd", "worst_mdd", "avg_expo", "port_excess", "port_mdd"]:
        df[c] = (df[c] * 100).round(2)
    df["avg_sharpe"] = df["avg_sharpe"].round(2)
    return df


def report(s: pd.DataFrame) -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    cols = ["strategy", "avg_excess", "n_pos", "n_4pp", "avg_alpha", "avg_mdd", "worst_mdd",
            "n_mdd30", "n_mdd40", "avg_sharpe", "avg_expo", "port_excess", "port_mdd"]
    for rate in RATES:
        print(f"\n################ 차입금리 {rate*100:.1f}% ################")
        for seg in SEGMENTS:
            g = s[(s.segment == seg) & (s.borrow == rate)]
            print(f"\n--- {seg}: 상시 레버리지 기준선 ---")
            print(fmt(g[g.strategy.str.startswith("const")])[cols].to_string(index=False))
        # MDD 제한별 dev 선정 → val
        dev = s[(s.segment == "dev") & (s.borrow == rate)].set_index("strategy")
        val = s[(s.segment == "val") & (s.borrow == rate)].set_index("strategy")
        print(f"\n--- MDD 제한별: dev에서 8개 시장 이상 충족 + 평균 초과 최대 → val 성과 ---")
        out = []
        for lim in MDD_LIMITS:
            ok = dev[dev[f"n_mdd{int(lim*100)}"] >= 8]
            if ok.empty:
                out.append({"mdd_limit": f"{int(lim*100)}%", "pick": "(없음)"})
                continue
            pick = ok["avg_excess"].idxmax()
            v, dv = val.loc[pick], dev.loc[pick]
            out.append({"mdd_limit": f"{int(lim*100)}%", "pick": pick,
                        "dev_excess": round(dv.avg_excess * 100, 2), "dev_worst_mdd": round(dv.worst_mdd * 100, 1),
                        "val_excess": round(v.avg_excess * 100, 2), "val_n_pos": v.n_pos, "val_n_4pp": v.n_4pp,
                        "val_alpha": round(v.avg_alpha * 100, 2) if pd.notna(v.avg_alpha) else np.nan,
                        "val_avg_mdd": round(v.avg_mdd * 100, 1), "val_worst_mdd": round(v.worst_mdd * 100, 1),
                        f"val_n_mdd{int(lim*100)}": v[f"n_mdd{int(lim*100)}"],
                        "val_port_excess": round(v.port_excess * 100, 2), "val_port_mdd": round(v.port_mdd * 100, 1)})
        print(pd.DataFrame(out).to_string(index=False))
        print("\n--- dev 타이밍알파 상위 8 (vt 계열) ---")
        vt = dev[~dev.index.str.startswith("const")].sort_values("avg_alpha", ascending=False).head(8)
        both = vt[["avg_excess", "avg_alpha", "worst_mdd"]].join(
            val[["avg_excess", "avg_alpha", "n_pos", "n_4pp", "worst_mdd", "port_excess", "port_mdd"]],
            lsuffix="_dev", rsuffix="_val")
        print((both * [100, 100, 100, 100, 100, 1, 1, 100, 100, 100]).round(2).to_string())


if __name__ == "__main__":
    main()
