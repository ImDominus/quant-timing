"""Synthetic index data generator - for running everything without a network.

`fetch_data.py` calls the Naver and Yahoo APIs directly, so it is unusable offline.
This module writes CSVs with the same schema (Date,Open,High,Low,Close,Volume) instead.
The same seed produces the same data.

What it reproduces:
  - volatility clustering (GARCH(1,1))
  - fat tails (Student-t innovations)
  - rare jumps and the volatility spike that follows them
  - different data start dates per market
  - **unreliable opens**: in some markets and years the open equals the previous
    close, which exercises the engine’s close-execution fallback
  - **missing volume**: in some markets and years volume is empty

This is not real market data. It exists to run the pipeline, the engine and the
checks, not to interpret strategy returns.

  python synth_data.py                 # generate only when data/ is empty
  python synth_data.py --overwrite     # overwrite existing CSVs
  python synth_data.py --seed 7        # a different seed
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_data import DATA_DIR, MARKETS

END = "2026-11-30"

# Data start date per market - mirrors the limits of the real data.
STARTS = {
    "kospi200": "2006-01-03",   # Naver provides it from this date
    "nifty50": "2007-09-17",
    "sp500": "1990-01-02",
    "nikkei225": "1990-01-04",
    "hangseng": "1990-01-02",
    "taiex": "1997-07-02",
    "dax": "1990-01-02",
    "ftse100": "1990-01-02",
    "asx200": "1992-11-23",
}

# Spans where the open equals the previous close (year range, inclusive).
# These trip the engine’s BAD_OPEN_RATIO test.
BAD_OPEN_YEARS = {
    "ftse100": [(1990, 2026)],   # nearly the whole span
    "asx200": [(2012, 2026)],
    "sp500": [(2000, 2005)],
}

# Spans where volume is empty
NO_VOLUME_YEARS = {
    "asx200": [(1992, 2026)],    # mostly empty
    "nikkei225": [(2000, 2001)],
    "hangseng": [(2000, 2001)],
    "taiex": [(2000, 2002)],
    "nifty50": [(2007, 2012)],
}

# GARCH(1,1) and jump parameters.
# Calibrated to the stylized facts of the real indices (2000-2026). Targets:
#   annualized volatility 0.156-0.242 (median 0.21),
#   daily log-return kurtosis 4.9-15.3 (median 8.5)
# omega is solved so the unconditional variance omega/(1-alpha-beta) hits the target,
# and nu (degrees of freedom) near 6 keeps tails fat without inflating kurtosis.
PARAMS = {
    #            mu        omega     alpha  beta   nu   jump_p  jump_s   target ann. vol
    "kospi200": dict(mu=0.00022, omega=4.65e-6, alpha=0.09, beta=0.89, nu=6.0, jump_p=0.0020, jump_s=0.028),  # 0.242
    "sp500":    dict(mu=0.00028, omega=2.96e-6, alpha=0.08, beta=0.90, nu=6.0, jump_p=0.0018, jump_s=0.025),  # 0.193
    "nikkei225":dict(mu=0.00012, omega=4.35e-6, alpha=0.09, beta=0.89, nu=6.5, jump_p=0.0018, jump_s=0.026),  # 0.234
    "hangseng": dict(mu=0.00018, omega=4.35e-6, alpha=0.10, beta=0.88, nu=6.0, jump_p=0.0020, jump_s=0.028),  # 0.234
    "taiex":    dict(mu=0.00015, omega=3.60e-6, alpha=0.09, beta=0.89, nu=7.0, jump_p=0.0015, jump_s=0.022),  # 0.213
    "nifty50":  dict(mu=0.00040, omega=3.34e-6, alpha=0.09, beta=0.89, nu=5.5, jump_p=0.0022, jump_s=0.030),  # 0.205
    "dax":      dict(mu=0.00026, omega=3.95e-6, alpha=0.09, beta=0.89, nu=6.5, jump_p=0.0018, jump_s=0.025),  # 0.223
    "ftse100":  dict(mu=0.00018, omega=2.51e-6, alpha=0.08, beta=0.90, nu=6.0, jump_p=0.0016, jump_s=0.024),  # 0.178
    "asx200":   dict(mu=0.00022, omega=1.93e-6, alpha=0.08, beta=0.90, nu=6.5, jump_p=0.0014, jump_s=0.021),  # 0.156
}

BASE_LEVEL = {"kospi200": 180.0, "sp500": 350.0, "nikkei225": 24000.0, "hangseng": 3000.0,
              "taiex": 9000.0, "nifty50": 4500.0, "dax": 1800.0, "ftse100": 2200.0, "asx200": 1500.0}


def _seed_for(key: str, seed: int) -> int:
    """Derive a deterministic seed from the market name and the base seed, so
    runs reproduce regardless of the order markets are generated in."""
    h = hashlib.sha256(f"{key}:{seed}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def _in_ranges(years: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(len(years), dtype=bool)
    for lo, hi in ranges:
        m |= (years >= lo) & (years <= hi)
    return m


def _calendar(start: str, end: str, rng: np.random.Generator) -> pd.DatetimeIndex:
    """Weekdays minus roughly 10 holidays a year."""
    days = pd.bdate_range(start, end)
    keep = rng.random(len(days)) > (10.0 / 252.0)
    return days[keep]


def generate(key: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(_seed_for(key, seed))
    p = PARAMS[key]
    idx = _calendar(STARTS[key], END, rng)
    n = len(idx)

    # --- log returns from GARCH(1,1) + Student-t + jumps
    nu = p["nu"]
    eps = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2.0))   # normalized to unit variance
    jump = (rng.random(n) < p["jump_p"]) * rng.normal(0.0, p["jump_s"], n)

    var = np.empty(n)
    ret = np.empty(n)
    var[0] = p["omega"] / max(1e-12, 1.0 - p["alpha"] - p["beta"])
    for t in range(n):
        if t > 0:
            var[t] = p["omega"] + p["alpha"] * (ret[t - 1] - p["mu"]) ** 2 + p["beta"] * var[t - 1]
        ret[t] = p["mu"] + np.sqrt(var[t]) * eps[t] + jump[t]

    close = BASE_LEVEL[key] * np.exp(np.cumsum(ret))
    sigma = np.sqrt(var)

    # --- Open: previous close plus an overnight gap. High/Low from the intraday path.
    prev_close = np.concatenate([[close[0] / np.exp(ret[0])], close[:-1]])
    gap = rng.normal(0.0, 0.35, n) * sigma
    open_ = prev_close * np.exp(gap)

    span = np.abs(rng.normal(0.0, 0.9, n)) * sigma + np.abs(ret) * 0.5
    mid_hi = np.maximum(open_, close)
    mid_lo = np.minimum(open_, close)
    high = mid_hi * np.exp(span * rng.random(n))
    low = mid_lo * np.exp(-span * rng.random(n))

    years = idx.year.to_numpy()

    # --- unreliable opens: for those years, overwrite the open with the previous close
    if key in BAD_OPEN_YEARS:
        bad = _in_ranges(years, BAD_OPEN_YEARS[key])
        open_ = np.where(bad, prev_close, open_)
        high = np.maximum(high, np.maximum(open_, close))
        low = np.minimum(low, np.minimum(open_, close))

    # --- Volume: lognormal, heavier when volatility is high
    vol = np.exp(rng.normal(0.0, 0.45, n)) * (1.0 + 6.0 * np.abs(ret) / np.maximum(sigma, 1e-9))
    volume = np.round(vol * 1.0e5).astype(float)
    if key in NO_VOLUME_YEARS:
        volume = np.where(_in_ranges(years, NO_VOLUME_YEARS[key]), np.nan, volume)

    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                      index=idx)
    df.index.name = "Date"
    return df.round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="generate synthetic index data offline")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing CSVs")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for key, (_, name) in MARKETS.items():
        path = DATA_DIR / f"{key}.csv"
        if path.exists() and not args.overwrite:
            print(f"[skip] {name}: {path.name} already present (use --overwrite to replace)")
            continue
        df = generate(key, args.seed)
        df.to_csv(path)
        print(f"[ok]   {name}: {len(df)} rows {df.index[0].date()} ~ {df.index[-1].date()}")


if __name__ == "__main__":
    main()
