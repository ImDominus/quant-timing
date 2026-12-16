"""합성 지수 데이터 생성기 — 네트워크 없이 전 구간을 돌리기 위한 것.

`fetch_data.py` 는 네이버·야후 API 를 직접 호출하므로 인터넷이 없는 환경에서는 쓸 수 없다.
이 모듈은 같은 스키마(Date,Open,High,Low,Close,Volume)의 CSV 를 만들어 그 자리를 대신한다.
시드가 같으면 결과도 같다.

재현하는 것:
  - 변동성 군집 (GARCH(1,1))
  - 두꺼운 꼬리 (Student-t 혁신)
  - 드문 점프와 그 뒤의 변동성 급등
  - 시장별 상장/수집 시작일 차이
  - **시가 불량**: 어떤 시장·연도는 시가가 전일 종가와 같다 (engine 의 종가 체결 대체 경로를 타게 한다)
  - **거래량 결측**: 어떤 시장·연도는 거래량이 비어 있다

실제 시세가 아니다. 전략의 수익률을 해석하는 용도가 아니라, 파이프라인·엔진·검증을 돌리는 용도다.

  python synth_data.py                 # data/ 가 비어 있을 때만 생성
  python synth_data.py --overwrite     # 기존 CSV 를 덮어쓴다
  python synth_data.py --seed 7        # 다른 시드
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_data import DATA_DIR, MARKETS

END = "2026-11-30"

# 시장별 수집 시작일 — 실데이터의 제약을 그대로 흉내낸다.
STARTS = {
    "kospi200": "2006-01-03",   # 네이버가 이 날짜부터 제공
    "nifty50": "2007-09-17",
    "sp500": "1990-01-02",
    "nikkei225": "1990-01-04",
    "hangseng": "1990-01-02",
    "taiex": "1997-07-02",
    "dax": "1990-01-02",
    "ftse100": "1990-01-02",
    "asx200": "1992-11-23",
}

# 시가 = 전일 종가인 구간 (연도 범위, 끝 포함). engine 의 BAD_OPEN_RATIO 판정을 타게 한다.
BAD_OPEN_YEARS = {
    "ftse100": [(1990, 2026)],   # 거의 전 기간
    "asx200": [(2012, 2026)],
    "sp500": [(2000, 2005)],
}

# 거래량이 비어 있는 구간
NO_VOLUME_YEARS = {
    "asx200": [(1992, 2026)],    # 대부분 비어 있음
    "nikkei225": [(2000, 2001)],
    "hangseng": [(2000, 2001)],
    "taiex": [(2000, 2002)],
    "nifty50": [(2007, 2012)],
}

# GARCH(1,1) + 점프 파라미터.
# 실제 지수(2000~2026)의 양식화된 사실에 맞춘 값이다. 목표치:
#   연율 변동성 0.156~0.242 (중앙값 0.21), 일간 로그수익률 첨도 4.9~15.3 (중앙값 8.5)
# omega 는 무조건부 분산 omega/(1-alpha-beta) 가 목표 변동성이 되도록 잡았고,
# nu(자유도) 6 은 첨도를 과하게 키우지 않으면서 꼬리를 두껍게 유지하는 값이다.
PARAMS = {
    #            mu        omega     alpha  beta   nu   jump_p  jump_s   목표 연율변동성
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
    """시장 이름과 시드로 결정적인 난수 시드를 만든다 (실행 순서와 무관하게 재현)."""
    h = hashlib.sha256(f"{key}:{seed}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def _in_ranges(years: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(len(years), dtype=bool)
    for lo, hi in ranges:
        m |= (years >= lo) & (years <= hi)
    return m


def _calendar(start: str, end: str, rng: np.random.Generator) -> pd.DatetimeIndex:
    """평일에서 연 10일 안팎의 휴장일을 뺀다."""
    days = pd.bdate_range(start, end)
    keep = rng.random(len(days)) > (10.0 / 252.0)
    return days[keep]


def generate(key: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(_seed_for(key, seed))
    p = PARAMS[key]
    idx = _calendar(STARTS[key], END, rng)
    n = len(idx)

    # --- GARCH(1,1) + Student-t + 점프로 로그수익률
    nu = p["nu"]
    eps = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2.0))   # 분산 1 로 정규화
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

    # --- 시가: 전일 종가에 밤사이 갭. 종가까지의 일중 경로로 고가/저가.
    prev_close = np.concatenate([[close[0] / np.exp(ret[0])], close[:-1]])
    gap = rng.normal(0.0, 0.35, n) * sigma
    open_ = prev_close * np.exp(gap)

    span = np.abs(rng.normal(0.0, 0.9, n)) * sigma + np.abs(ret) * 0.5
    mid_hi = np.maximum(open_, close)
    mid_lo = np.minimum(open_, close)
    high = mid_hi * np.exp(span * rng.random(n))
    low = mid_lo * np.exp(-span * rng.random(n))

    years = idx.year.to_numpy()

    # --- 시가 불량: 해당 연도는 시가를 전일 종가로 덮는다
    if key in BAD_OPEN_YEARS:
        bad = _in_ranges(years, BAD_OPEN_YEARS[key])
        open_ = np.where(bad, prev_close, open_)
        high = np.maximum(high, np.maximum(open_, close))
        low = np.minimum(low, np.minimum(open_, close))

    # --- 거래량: 로그정규, 변동성이 클수록 많다
    vol = np.exp(rng.normal(0.0, 0.45, n)) * (1.0 + 6.0 * np.abs(ret) / np.maximum(sigma, 1e-9))
    volume = np.round(vol * 1.0e5).astype(float)
    if key in NO_VOLUME_YEARS:
        volume = np.where(_in_ranges(years, NO_VOLUME_YEARS[key]), np.nan, volume)

    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
                      index=idx)
    df.index.name = "Date"
    return df.round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="오프라인 합성 지수 데이터 생성")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--overwrite", action="store_true", help="기존 CSV 를 덮어쓴다")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    for key, (_, name) in MARKETS.items():
        path = DATA_DIR / f"{key}.csv"
        if path.exists() and not args.overwrite:
            print(f"[skip] {name}: {path.name} 있음 (--overwrite 로 덮어쓰기)")
            continue
        df = generate(key, args.seed)
        df.to_csv(path)
        print(f"[ok]   {name}: {len(df)}행 {df.index[0].date()} ~ {df.index[-1].date()}")


if __name__ == "__main__":
    main()
