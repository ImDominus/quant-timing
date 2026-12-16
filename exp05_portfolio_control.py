"""실험 5: 단일 계좌 통합 포트폴리오 + 포트폴리오 수준 MDD 제어.

시장 규칙 (시장별 신호 비중, 포트폴리오에서는 1/9씩)
  idx            : 1.0 (벤치마크: 9개 지수 동일가중, 5일 리밸런싱)
  const_1.5      : 상시 1.5배
  vt_1.0_H       : 평상시 1.0, 고변동성 H
  vtup_1.0_H     : 고변동성이면서 종가 > SMA200일 때만 H (하락장 속 고변동성엔 1.0)
  vt_1.2_2.0_tr  : 평상시 1.2, 고변동성 2.0, SMA200 아래이고 고변동성 아니면 1.0

포트폴리오 제어 (t일 종가까지 정보로 전체 스케일 결정)
  none / vol{20,60}_{12,15,20}: 바스켓 변동성 목표 / dd_A,B,C: 최근 1년 고점 대비 낙폭 단계 축소 / combo

구간
  stress 2008~2014 : 금융위기 포함. 변동성 임계값 학습구간(2000~2014)과 겹치므로 참고용
  dev    2015~2021 : 후보 선정
  val    2022~2026.11 : 보고용
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import threshold
from engine import load_all, metrics, vol_n
from portfolio import (align, build_panel, ctl_both, ctl_drawdown, ctl_voltarget,
                       make_ctx, simulate_portfolio)

OUT = Path(__file__).resolve().parent / "results"
SEGS = {"stress": ("2008-01-01", "2014-12-31"), "dev": ("2015-01-01", "2021-12-31"),
        "val": ("2022-01-01", None)}
OFFSETS = range(5)
MDD_LIMITS = (0.20, 0.25, 0.30, 0.35, 0.40)

DD = {"dd_A": ((0.10, 0.5), (0.20, 0.25)),
      "dd_B": ((0.15, 0.5), (0.25, 0.25)),
      "dd_C": ((0.10, 0.75), (0.20, 0.5))}


def controls():
    c = {"none": None}
    for win in (20, 60):
        for tv in (0.12, 0.15, 0.20):
            c[f"vol{win}_{int(tv*100)}"] = ctl_voltarget(tv, win)
    for k, lv in DD.items():
        c[k] = ctl_drawdown(lv)
    c["vol60_15+dd_B"] = ctl_both(ctl_voltarget(0.15, 60), ctl_drawdown(DD["dd_B"]))
    return c


def market_rules(data):
    rules = {"idx": {}, "const_1.5": {}, "vt_1.0_1.5": {}, "vt_1.0_2.0": {},
             "vtup_1.0_1.5": {}, "vtup_1.0_2.0": {}, "vt_1.2_2.0_tr": {}}
    for k, df in data.items():
        c = df["Close"]
        sig = vol_n(c, 20)
        hi = (sig >= threshold(sig, "fixed")) & sig.notna()
        sma = c.rolling(200, min_periods=200).mean()
        up, down = c > sma, c < sma
        one = pd.Series(1.0, c.index)
        rules["idx"][k] = one
        rules["const_1.5"][k] = one * 1.5
        for H in (1.5, 2.0):
            rules[f"vt_1.0_{H}"][k] = pd.Series(np.where(hi, H, 1.0), c.index)
            rules[f"vtup_1.0_{H}"][k] = pd.Series(np.where(hi & up, H, 1.0), c.index)
        rules["vt_1.2_2.0_tr"][k] = pd.Series(np.where(hi, 2.0, np.where(down, 1.0, 1.2)), c.index)
    return rules


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load_all("auto")
    panel = build_panel(data)
    ctx = make_ctx(panel)
    common_end = min(d.index[-1] for d in data.values())
    rules = {k: align(panel, v) for k, v in market_rules(data).items()}
    ctls = controls()
    jobs = [("idx", "none")] + [(r, c) for r in rules if r != "idx" for c in ctls]
    print(f"조합 {len(jobs)}개 × 구간 {len(SEGS)} × offset {len(OFFSETS)}", flush=True)

    rows, t0 = [], time.time()
    for j, (rname, cname) in enumerate(jobs):
        for seg, (s, e) in SEGS.items():
            e = e or common_end
            for off in OFFSETS:
                r = simulate_portfolio(panel, rules[rname], s, e, 5, off,
                                       control=ctls[cname], ctx=ctx)
                m = metrics(r.equity)
                rows.append({"rule": rname, "control": cname, "segment": seg, "offset": off,
                             **m, "avg_gross": float(r.gross.iloc[1:].mean()),
                             "max_gross": float(r.gross.max()), "turnover": r.turnover})
        if j % 10 == 0:
            print(f"  {j + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)

    d = pd.DataFrame(rows)
    bench = d[(d.rule == "idx")].set_index(["segment", "offset"])["cagr"]
    d["excess"] = d["cagr"] - [bench[(s, o)] for s, o in zip(d.segment, d.offset)]
    d.to_csv(OUT / "exp05_runs.csv", index=False)

    s = (d.groupby(["rule", "control", "segment"])
         .agg(cagr=("cagr", "mean"), excess=("excess", "mean"), excess_min=("excess", "min"),
              mdd=("mdd", "mean"), mdd_worst=("mdd", "min"), sharpe=("sharpe", "mean"),
              calmar=("calmar", "mean"), gross=("avg_gross", "mean"),
              max_gross=("max_gross", "max"), turnover=("turnover", "mean"))
         .reset_index())
    w = s.pivot_table(index=["rule", "control"], columns="segment",
                      values=["excess", "excess_min", "mdd_worst", "sharpe", "gross", "cagr", "turnover"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w.to_csv(OUT / "exp05_summary.csv", index=False)
    report(w)


def report(w: pd.DataFrame) -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    cols = ["rule", "control",
            "excess_stress", "mdd_worst_stress",
            "excess_dev", "excess_min_dev", "mdd_worst_dev", "sharpe_dev",
            "excess_val", "mdd_worst_val", "sharpe_val", "gross_dev", "turnover_dev"]

    def f(x):
        x = x.copy()
        for c in x.columns:
            if c.startswith(("excess", "mdd", "gross")):
                x[c] = (x[c] * 100).round(2)
            elif c.startswith(("sharpe", "turnover")):
                x[c] = x[c].round(2)
        return x

    idx = w[w.rule == "idx"].iloc[0]
    print("\n벤치마크(9개 지수 동일가중) CAGR / 최악 MDD:")
    for seg in SEGS:
        print(f"  {seg}: {idx[f'cagr_{seg}']*100:.2f}% / {idx[f'mdd_worst_{seg}']*100:.1f}%")

    print("\n===== 제어 없음 (시장 규칙만) =====")
    print(f(w[w.control == "none"][cols]).to_string(index=False))

    print("\n===== 개발 구간 초과수익 상위 20 =====")
    print(f(w[w.rule != "idx"].sort_values("excess_dev", ascending=False)[cols].head(20)).to_string(index=False))

    print("\n===== MDD 제한별 선정 (dev 최악 offset MDD 충족 + dev 초과 최대) → stress / val =====")
    out = []
    for lim in MDD_LIMITS:
        ok = w[(w.rule != "idx") & (w.mdd_worst_dev >= -lim)]
        if ok.empty:
            out.append({"limit": f"{int(lim*100)}%", "pick": "(없음)"})
            continue
        p = ok.sort_values("excess_dev", ascending=False).iloc[0]
        out.append({"limit": f"{int(lim*100)}%", "pick": f"{p.rule} | {p.control}",
                    "dev_ex": round(p.excess_dev * 100, 2), "dev_mdd": round(p.mdd_worst_dev * 100, 1),
                    "val_ex": round(p.excess_val * 100, 2), "val_mdd": round(p.mdd_worst_val * 100, 1),
                    "stress_ex": round(p.excess_stress * 100, 2), "stress_mdd": round(p.mdd_worst_stress * 100, 1),
                    "gross_dev": round(p.gross_dev * 100, 0)})
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
