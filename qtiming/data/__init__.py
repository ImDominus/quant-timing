"""Market data: where it lives, which markets exist, and how it is loaded.

Two interchangeable sources write the same CSV schema into `data/`:
  fetch   downloads real index bars and needs internet
  synth   generates calibrated synthetic bars and does not

`quality` reports on whichever of the two is on disk, and `load_market` is what
the engine consumes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DEFAULT, Config

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# filename: (ticker, display name). A "naver:" prefix means Naver Finance,
# everything else comes from Yahoo. Yahoo has no history for KOSPI200, and
# Naver provides it from 2006-01-03 onwards.
MARKETS = {
    "kospi200": ("naver:KPI200", "KOSPI200"),
    "sp500": ("^GSPC", "S&P500"),
    "nikkei225": ("^N225", "Nikkei225"),
    "hangseng": ("^HSI", "Hang Seng"),
    "taiex": ("^TWII", "TAIEX"),
    "nifty50": ("^NSEI", "Nifty50"),
    "dax": ("^GDAXI", "DAX"),
    "ftse100": ("^FTSE", "FTSE100"),
    "asx200": ("^AXJO", "ASX200"),
}


def load_market(key: str, exec_mode: str = "auto", cfg: Config = DEFAULT) -> pd.DataFrame:
    """OHLCV plus Exec (the price used to execute on day t) and exec_src.

    exec_mode: "auto" uses the open where it can be trusted and the close
    otherwise; "close" always uses the close.

    A year is condemned when the open equals the previous close, or the close,
    on more than cfg.bad_open_ratio of its days. That whole year then executes
    at the close, which is the conservative choice.
    """
    df = pd.read_csv(DATA_DIR / f"{key}.csv", index_col=0, parse_dates=True)
    df = df[df["Close"].notna() & (df["Close"] > 0)].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.loc[df["Volume"] <= 0, "Volume"] = np.nan

    prev_close = df["Close"].shift(1)
    yr = df.index.year
    eq_prev = (df["Open"] == prev_close).groupby(yr).transform("mean")
    eq_close = (df["Open"] == df["Close"]).groupby(yr).transform("mean")
    bad_year = (eq_prev > cfg.bad_open_ratio) | (eq_close > cfg.bad_open_ratio)
    bad_row = df["Open"].isna() | (df["Open"] <= 0)

    use_open = (~bad_year) & (~bad_row)
    if exec_mode == "close":
        use_open[:] = False
    df["Exec"] = np.where(use_open, df["Open"], df["Close"])
    df["exec_src"] = np.where(use_open, "open", "close")
    return df


def load_all(exec_mode: str = "auto", cfg: Config = DEFAULT) -> dict[str, pd.DataFrame]:
    return {k: load_market(k, exec_mode, cfg) for k in MARKETS}


def available() -> list[str]:
    """Markets that currently have a CSV on disk."""
    return [k for k in MARKETS if (DATA_DIR / f"{k}.csv").exists()]
