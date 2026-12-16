"""실험 2-A: 무차입·최대 100% 조건에서 지수 대비 +4%p가 이론적으로 가능한가.

핵심 관찰: 주식 비중 ≤ 100%이면 지수를 이기는 유일한 방법은
"현금 수익률보다 나쁜 구간에 주식을 덜 들고 있는 것"이다. MDD를 희생해 수익을 사는 레버는 없다.
따라서 '하락 구간을 얼마나 맞혀야 +4%p가 되는가'를 오라클(미래를 아는 전략)로 잰다.

1) 최악 주간 회피: 100% 보유하되 미래 5일 수익률 하위 q% 주간만 현금
2) 노이즈 오라클: 5일마다 "다음 5일 수익률 > 현금" 여부를 확률 p로 맞힌다 (틀리면 반대 포지션)
   → 지수 대비 +4%p에 필요한 적중률
3) 시장의 주간 상승 비율(항상 매수 전략의 '적중률') 함께 표기

미래 데이터를 의도적으로 쓰는 상한 분석이며 전략이 아니다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from engine import CASH_RATE, load_all, metrics, simulate
from fetch_data import MARKETS

OUT = Path(__file__).resolve().parent / "results"
SEGMENTS = {"dev": ("2015-01-01", "2021-12-31"), "val": ("2022-01-01", None)}
AVOID_Q = (0.01, 0.02, 0.05, 0.10, 0.20)
ACC = (0.55, 0.60, 0.65, 0.70, 0.80, 1.00)
SEEDS = 10


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load_all("auto")
    common_end = min(d.index[-1] for d in data.values())
    cash5 = (1 + CASH_RATE) ** (7 / 365) - 1
    rows = []
    for key, df in data.items():
        ex = df["Exec"]
        fwd = ex.shift(-6) / ex.shift(-1) - 1  # t일 신호 → t+1 체결 ~ t+6 체결 구간 수익률
        for seg, (s, e) in SEGMENTS.items():
            e = e or common_end
            bh = metrics(simulate(df, pd.Series(1.0, df.index), s, e, rebal_every=10**9).equity)
            m = (df.index >= s) & (df.index <= e)
            up_rate = float((fwd[m] > cash5).mean())
            rec = {"market": key, "segment": seg, "index_cagr": bh["cagr"],
                   "index_mdd": bh["mdd"], "week_up_rate": up_rate}
            # 1) 최악 주간 회피 (같은 구간 분포 기준 하위 q%)
            for q in AVOID_Q:
                cut = fwd[m].quantile(q)
                tgt = pd.Series(np.where(fwd <= cut, 0.0, 1.0), df.index)
                ms = [metrics(simulate(df, tgt, s, e, 5, off).equity) for off in range(5)]
                rec[f"avoid{int(q * 100)}_excess"] = np.mean([x["cagr"] for x in ms]) - bh["cagr"]
                rec[f"avoid{int(q * 100)}_mdd"] = np.mean([x["mdd"] for x in ms])
            # 2) 노이즈 오라클
            oracle = (fwd > cash5).astype(float).to_numpy()
            for p in ACC:
                cg = []
                for seed in range(SEEDS):
                    rng = np.random.default_rng(seed)
                    hit = rng.random(len(oracle)) < p
                    tgt = pd.Series(np.where(hit, oracle, 1 - oracle), df.index)
                    cg.append(metrics(simulate(df, tgt, s, e, 5, seed % 5).equity)["cagr"])
                rec[f"acc{int(p * 100)}_excess"] = np.mean(cg) - bh["cagr"]
            rows.append(rec)
            print(f"  {key:10s} {seg} 완료", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "exp02_bounds.csv", index=False)
    pd.set_option("display.width", 250)
    pct = [c for c in res.columns if c not in ("market", "segment")]
    for seg in SEGMENTS:
        g = res[res["segment"] == seg].copy()
        g[pct] = (g[pct] * 100).round(1)
        print(f"\n===== {seg}: 상한 분석 (%, 지수 대비 초과 CAGR) =====")
        print(g[["market", "index_cagr", "week_up_rate"]
                + [f"avoid{int(q * 100)}_excess" for q in AVOID_Q]].to_string(index=False))
        print(g[["market"] + [f"acc{int(p * 100)}_excess" for p in ACC]].to_string(index=False))
        avg = g[pct].mean().round(1)
        print("평균:", avg.to_dict())


if __name__ == "__main__":
    main()
