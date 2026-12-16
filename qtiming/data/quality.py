"""Data quality check: open-price reliability, gaps and volume coverage, by
market and period.
Run with: python -m qtiming data check
"""
import numpy as np
import pandas as pd

from . import DATA_DIR, MARKETS

def load(key: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{key}.csv", index_col=0, parse_dates=True)
    return df


def main(run=None) -> pd.DataFrame:
    """Build the per-market, per-year quality table and print a summary.

    With a `runstore.Run`, the table is written into that run's directory.
    """
    rows = []
    for key, (_, name) in MARKETS.items():
        df = load(key)
        df = df[df.index >= "2000-01-01"]
        prev_close = df["Close"].shift(1)
        r = df["Close"].pct_change()
        g = df.groupby(df.index.year)
        for yr, d in g:
            pc = prev_close.loc[d.index]
            rows.append({
                "market": key, "year": yr, "rows": len(d),
                "close_nan": int(d["Close"].isna().sum()),
                "open_nan_or_0": int((d["Open"].isna() | (d["Open"] <= 0)).sum()),
                "open_eq_close": round(float((d["Open"] == d["Close"]).mean()), 3),
                "open_eq_prevclose": round(float((d["Open"] == pc).mean()), 3),
                "high_eq_low": round(float((d["High"] == d["Low"]).mean()), 3),
                "vol_zero_or_nan": round(float((d["Volume"].isna() | (d["Volume"] <= 0)).mean()), 3),
                "max_abs_ret": round(float(r.loc[d.index].abs().max()), 3),
            })
    q = pd.DataFrame(rows)
    if run is not None:
        run.save(q, "data_quality")

    # Per-market summary: years where the open looks unreliable
    # (open==close or open==prev_close in more than 20% of days)
    pd.set_option("display.width", 200)
    for key in MARKETS:
        d = q[q["market"] == key]
        bad = d[(d["open_eq_close"] > 0.2) | (d["open_eq_prevclose"] > 0.2) | (d["open_nan_or_0"] > 0)]
        novol = d[d["vol_zero_or_nan"] > 0.5]["year"].tolist()
        print(f"\n[{key}] {d['year'].min()}~{d['year'].max()}, rows {d['rows'].sum()}, "
              f"close gaps {d['close_nan'].sum()}, max daily move {d['max_abs_ret'].max():.3f}")
        print(f"  years with volume mostly missing (>50%): {novol if novol else 'none'}")
        if len(bad):
            print("  years with a suspect open:")
            print(bad[["year", "open_nan_or_0", "open_eq_close", "open_eq_prevclose", "high_eq_low"]]
                  .to_string(index=False))
        else:
            print("  years with a suspect open: none")
    return q
