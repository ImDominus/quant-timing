"""Download daily index bars (direct Yahoo chart API calls, no extra packages).

A CSV that has already been downloaded is reused; only missing ones are fetched.
  python -m qtiming data fetch            # download only the markets that are missing
  python -m qtiming data fetch --refresh  # re-download everything
"""
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
import pandas as pd

from . import DATA_DIR, MARKETS

START = datetime(1990, 1, 1, tzinfo=timezone.utc)  # pre-2000 is stored but not searched over
UA = "Mozilla/5.0"


def fetch_naver(symbol: str) -> pd.DataFrame:
    end = datetime.now().strftime("%Y%m%d")
    url = ("https://api.finance.naver.com/siseJson.naver?"
           f"symbol={symbol}&requestType=1&startTime=19900101&endTime={end}&timeframe=day")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if line.startswith('["') and line[2:3].isdigit():
            v = json.loads(line)
            rows.append(v[:6])
    df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    return df.set_index("Date").sort_index()


def fetch_one(ticker: str) -> pd.DataFrame:
    if ticker.startswith("naver:"):
        return fetch_naver(ticker.split(":", 1)[1])
    q = urllib.parse.urlencode({
        "period1": int(START.timestamp()),
        "period2": int(time.time()),
        "interval": "1d",
        "events": "div,split",
        "includeAdjustedClose": "true",
    })
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.load(r)
    res = payload["chart"]["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "UTC")
    quote = res["indicators"]["quote"][0]
    idx = (pd.to_datetime(res["timestamp"], unit="s", utc=True)
           .tz_convert(tz).tz_localize(None).normalize())
    df = pd.DataFrame({
        "Open": quote["open"], "High": quote["high"], "Low": quote["low"],
        "Close": quote["close"], "Volume": quote["volume"],
    }, index=idx)
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def main(refresh: bool = False) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for key, (ticker, name) in MARKETS.items():
        path = DATA_DIR / f"{key}.csv"
        if path.exists() and not refresh:
            print(f"[skip] {name}: {path.name} already present")
            continue
        for attempt in range(3):
            try:
                df = fetch_one(ticker)
                df.to_csv(path)
                print(f"[ok]   {name}: {len(df)} rows {df.index[0].date()} ~ {df.index[-1].date()}")
                break
            except Exception as e:  # retry on network errors
                print(f"[retry {attempt + 1}] {name}: {e}")
                time.sleep(5)
        else:
            print(f"[FAIL] {name}")
        time.sleep(1.5)
