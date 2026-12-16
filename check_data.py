"""데이터 품질 점검: 시가 신뢰성, 결측, 거래량 커버리지를 시장·기간별로 본다.
결과: results/data_quality.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_data import DATA_DIR, MARKETS

OUT = Path(__file__).resolve().parent / "results"


def load(key: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{key}.csv", index_col=0, parse_dates=True)
    return df


def main() -> None:
    OUT.mkdir(exist_ok=True)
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
    q.to_csv(OUT / "data_quality.csv", index=False)

    # 시장별 요약: 시가가 의심스러운 연도(시가=종가 or 시가=전일종가 비율 > 20%)
    pd.set_option("display.width", 200)
    for key in MARKETS:
        d = q[q["market"] == key]
        bad = d[(d["open_eq_close"] > 0.2) | (d["open_eq_prevclose"] > 0.2) | (d["open_nan_or_0"] > 0)]
        novol = d[d["vol_zero_or_nan"] > 0.5]["year"].tolist()
        print(f"\n[{key}] {d['year'].min()}~{d['year'].max()}, 행 {d['rows'].sum()}, "
              f"종가결측 {d['close_nan'].sum()}, 최대 일변동 {d['max_abs_ret'].max():.3f}")
        print(f"  거래량 대부분 없음(>50%) 연도: {novol if novol else '없음'}")
        if len(bad):
            print("  시가 의심 연도:")
            print(bad[["year", "open_nan_or_0", "open_eq_close", "open_eq_prevclose", "high_eq_low"]]
                  .to_string(index=False))
        else:
            print("  시가 의심 연도: 없음")


if __name__ == "__main__":
    main()
