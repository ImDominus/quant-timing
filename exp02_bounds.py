"""Experiment 2-A: is +4pp over the index reachable at all without leverage, capped at 100%?

The key observation: with an equity weight <= 100%, the only way to beat the index
is to hold less equity through stretches that do worse than cash. There is no lever
that buys return by giving up drawdown.
So this measures how accurately drawdowns would have to be called to reach +4pp,
using an oracle that can see the future.

1) avoid the worst weeks: hold 100% but sit in cash through the bottom q% of forward 5-day returns
2) noisy oracle: every 5 days, call "next 5-day return > cash" correctly with probability p
   (taking the opposite position when wrong)
   -> the hit rate needed for +4pp over the index
3) the market’s weekly up-ratio (the hit rate of simply always being long) is shown alongside

This deliberately uses future data as an upper-bound analysis. It is not a strategy.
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
        fwd = ex.shift(-6) / ex.shift(-1) - 1  # day t signal -> return from t+1 to t+6 execution
        for seg, (s, e) in SEGMENTS.items():
            e = e or common_end
            bh = metrics(simulate(df, pd.Series(1.0, df.index), s, e, rebal_every=10**9).equity)
            m = (df.index >= s) & (df.index <= e)
            up_rate = float((fwd[m] > cash5).mean())
            rec = {"market": key, "segment": seg, "index_cagr": bh["cagr"],
                   "index_mdd": bh["mdd"], "week_up_rate": up_rate}
            # 1) avoid the worst weeks (bottom q% of the same period’s distribution)
            for q in AVOID_Q:
                cut = fwd[m].quantile(q)
                tgt = pd.Series(np.where(fwd <= cut, 0.0, 1.0), df.index)
                ms = [metrics(simulate(df, tgt, s, e, 5, off).equity) for off in range(5)]
                rec[f"avoid{int(q * 100)}_excess"] = np.mean([x["cagr"] for x in ms]) - bh["cagr"]
                rec[f"avoid{int(q * 100)}_mdd"] = np.mean([x["mdd"] for x in ms])
            # 2) noisy oracle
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
            print(f"  {key:10s} {seg} done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "exp02_bounds.csv", index=False)
    pd.set_option("display.width", 250)
    pct = [c for c in res.columns if c not in ("market", "segment")]
    for seg in SEGMENTS:
        g = res[res["segment"] == seg].copy()
        g[pct] = (g[pct] * 100).round(1)
        print(f"\n===== {seg}: upper-bound analysis (%, excess CAGR over the index) =====")
        print(g[["market", "index_cagr", "week_up_rate"]
                + [f"avoid{int(q * 100)}_excess" for q in AVOID_Q]].to_string(index=False))
        print(g[["market"] + [f"acc{int(p * 100)}_excess" for p in ACC]].to_string(index=False))
        avg = g[pct].mean().round(1)
        print("mean:", avg.to_dict())


if __name__ == "__main__":
    main()
