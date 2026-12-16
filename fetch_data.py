"""지수 일봉 데이터 다운로드 (Yahoo chart API 직접 호출, 추가 패키지 없음).

이미 받은 CSV가 있으면 재사용하고, 없을 때만 받는다.
  python fetch_data.py            # 없는 시장만 다운로드
  python fetch_data.py --refresh  # 전부 다시 받기
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

# 파일명: (티커, 표시명). "naver:" 접두어는 네이버 증권, 나머지는 Yahoo.
# KOSPI200은 Yahoo에 이력이 없고 네이버는 2006-01-03부터 제공한다.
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

START = datetime(1990, 1, 1, tzinfo=timezone.utc)  # 2000년 이전은 저장만, 탐색엔 미사용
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    for key, (ticker, name) in MARKETS.items():
        path = DATA_DIR / f"{key}.csv"
        if path.exists() and not args.refresh:
            print(f"[skip] {name}: {path.name} 있음")
            continue
        for attempt in range(3):
            try:
                df = fetch_one(ticker)
                df.to_csv(path)
                print(f"[ok]   {name}: {len(df)}행 {df.index[0].date()} ~ {df.index[-1].date()}")
                break
            except Exception as e:  # 네트워크 오류는 재시도
                print(f"[retry {attempt + 1}] {name}: {e}")
                time.sleep(5)
        else:
            print(f"[FAIL] {name}")
        time.sleep(1.5)


if __name__ == "__main__":
    main()
