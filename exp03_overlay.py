"""실험 2-B: 기본 비중 상향 + 하락 회피 오버레이.

기본 비중 base ∈ {0.5, 0.7, 0.9, 1.0}
고변동성(vol20 ≥ 학습구간 80% 분위수) → 1.0 (반등 포착, 기존 기준 전략의 핵심)
하락 추세(down) → low (추세 필터: 종가 < SMA100/200, 또는 252일 수익률 < 0)
우선순위: vol = 고변동성이면 하락 추세여도 1.0 / trend = 하락 추세면 고변동성이어도 low

후보 선정은 개발 구간(2015~2021) 성과로만, 검증 구간(2022~)은 보고만 한다.
다중검정: 그리드 전체 후보 수를 함께 출력한다.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import SEGMENTS, TRAIN, threshold
from engine import combine_equal_weight, load_all, metrics, simulate, vol_n

OUT = Path(__file__).resolve().parent / "results"
OFFSETS = range(5)
BASES = (0.5, 0.7, 0.9, 1.0)
FILTERS = ("none", "sma100", "sma200", "mom252")
LOWS = (0.0, 0.3, 0.5)
PRIORITY = ("vol", "trend")
USE_VOL = (True, False)


def downtrend(close: pd.Series, kind: str) -> pd.Series:
    if kind == "none":
        return pd.Series(False, close.index)
    if kind.startswith("sma"):
        n = int(kind[3:])
        return close < close.rolling(n, min_periods=n).mean()
    if kind == "mom252":
        return close / close.shift(252) - 1 < 0
    raise ValueError(kind)


def grid():
    for base, filt, low, pri, uv in itertools.product(BASES, FILTERS, LOWS, PRIORITY, USE_VOL):
        if filt == "none" and (low != LOWS[0] or pri != PRIORITY[0]):
            continue
        if filt != "none" and low >= base:
            continue
        if not uv and pri == "trend":
            continue  # 변동성 신호 없으면 우선순위 무의미
        name = f"b{int(base*100)}_{'v' if uv else 'nov'}_{filt}"
        if filt != "none":
            name += f"_lo{int(low*100)}_{pri}"
        yield name, dict(base=base, filt=filt, low=low, pri=pri, use_vol=uv)


def target(close, hi, cfg):
    down = downtrend(close, cfg["filt"])
    base, low = cfg["base"], cfg["low"]
    hi = hi if cfg["use_vol"] else pd.Series(False, close.index)
    if cfg["pri"] == "vol":
        w = np.where(hi, 1.0, np.where(down, low, base))
    else:
        w = np.where(down, low, np.where(hi, 1.0, base))
    return pd.Series(w, close.index)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load_all("auto")
    common_end = min(d.index[-1] for d in data.values())
    configs = list(grid())
    print(f"후보 수: {len(configs)}", flush=True)

    rows, port_eq = [], {}
    for key, df in data.items():
        close = df["Close"]
        sig = vol_n(close, 20)
        thr = threshold(sig, "fixed")
        hi = (sig >= thr) & sig.notna()
        for seg, (s, e) in SEGMENTS.items():
            e = e or common_end
            bh = simulate(df, pd.Series(1.0, df.index), s, e, rebal_every=10**9)
            bh_m = metrics(bh.equity)
            port_eq.setdefault((seg, "index_100", 0), {})[key] = bh.equity
            for name, cfg in configs:
                tgt = target(close, hi, cfg)
                ms, ex = [], []
                for off in OFFSETS:
                    r = simulate(df, tgt, s, e, 5, off)
                    ms.append(metrics(r.equity))
                    ex.append(r.exposure.iloc[1:].mean())
                    if off == 0:
                        port_eq.setdefault((seg, name, 0), {})[key] = r.equity
                rows.append({"market": key, "segment": seg, "strategy": name, **cfg,
                             "cagr": np.mean([m["cagr"] for m in ms]),
                             "mdd": np.min([m["mdd"] for m in ms]),
                             "index_cagr": bh_m["cagr"], "index_mdd": bh_m["mdd"],
                             "avg_exposure": np.mean(ex)})
        print(f"  {key} 완료", flush=True)

    d = pd.DataFrame(rows)
    d["excess"] = d["cagr"] - d["index_cagr"]
    d.to_csv(OUT / "exp03_by_market.csv", index=False)

    port = {(seg, n): metrics(combine_equal_weight(eqs)) for (seg, n, _), eqs in port_eq.items()}
    summ = (d.groupby(["segment", "strategy"])
            .agg(avg_excess=("excess", "mean"), median_excess=("excess", "median"),
                 n_pos=("excess", lambda x: int((x > 0).sum())),
                 n_4pp=("excess", lambda x: int((x >= 0.04).sum())),
                 avg_mdd=("mdd", "mean"), worst_mdd=("mdd", "min"),
                 avg_index_mdd=("index_mdd", "mean"),
                 n_mdd30=("mdd", lambda x: int((x >= -0.30).sum())),
                 avg_expo=("avg_exposure", "mean"))
            .reset_index())
    summ["port_excess"] = [port[(r.segment, r.strategy)]["cagr"] - port[(r.segment, "index_100")]["cagr"]
                           for r in summ.itertuples()]
    summ["port_mdd"] = [port[(r.segment, r.strategy)]["mdd"] for r in summ.itertuples()]
    wide = summ.pivot(index="strategy", columns="segment")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.sort_values("avg_excess_dev", ascending=False)
    wide.to_csv(OUT / "exp03_summary.csv")

    pct = [c for c in wide.columns if any(k in c for k in ("excess", "mdd", "expo")) and not c.startswith("n_")]
    show = wide.copy()
    show[pct] = (show[pct] * 100).round(2)
    cols = ["avg_excess_dev", "n_pos_dev", "avg_mdd_dev", "worst_mdd_dev",
            "avg_excess_val", "n_pos_val", "n_4pp_val", "avg_mdd_val", "worst_mdd_val",
            "n_mdd30_val", "avg_expo_val", "port_excess_val", "port_mdd_val"]
    pd.set_option("display.width", 250)
    print("\n===== 개발 구간 초과수익 상위 15 (선정은 dev만, val은 보고용) =====")
    print(show[cols].head(15).to_string())
    print("\n===== 참고: 변동성만 쓰는 기본비중 변형 =====")
    ref = [i for i in show.index if "_none" in i]
    print(show.loc[ref, cols].to_string())
    print("\n===== 참고: 검증 구간 상위 5 (사후 확인용, 선정에 쓰면 안 됨) =====")
    print(show.sort_values("avg_excess_val", ascending=False)[cols].head(5).to_string())


if __name__ == "__main__":
    main()
