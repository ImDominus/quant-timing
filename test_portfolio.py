"""통합 시뮬레이터 검증: 시장이 1개면 단일 시장 엔진과 결과가 같아야 한다."""
import numpy as np
import pandas as pd

from engine import load_market, simulate, vol_n
from portfolio import align, build_panel, ctl_drawdown, make_ctx, simulate_portfolio


def main():
    df = load_market("sp500")
    sig = vol_n(df["Close"], 20)
    panel = build_panel({"sp500": df})
    # 비중이 정확히 1.0이면 단일 엔진은 비용만큼 매수를 줄이고(현금 ≥ 0 유지)
    # 통합 엔진은 소액 차입으로 처리해 1e-4 이내 차이가 난다. 그 외 비중은 완전 일치해야 한다.
    for lo, tol in ((1.2, 1e-12), (0.6, 1e-12), (1.0, 1e-4)):
        tgt = pd.Series(np.where(sig > sig.quantile(0.8), 2.0, lo), df.index)
        sw = align(panel, {"sp500": tgt})
        for off in range(5):
            a = simulate(df, tgt, "2015-01-01", "2021-12-31", 5, off, max_weight=2.0).equity
            b = simulate_portfolio(panel, sw, "2015-01-01", "2021-12-31", 5, off).equity
            assert float((a / b - 1).abs().max()) <= tol, (lo, off, a.iloc[-1], b.iloc[-1])
    # 2개 시장 동일 데이터 → 1개 시장과 같은 결과
    panel2 = build_panel({"a": df, "b": df})
    sw2 = align(panel2, {"a": tgt, "b": tgt})
    c = simulate_portfolio(panel2, sw2, "2015-01-01", "2021-12-31", 5, 0).equity
    b = simulate_portfolio(panel, sw, "2015-01-01", "2021-12-31", 5, 0).equity
    # 시장별로 순차 체결하므로 앞 시장의 거래비용만큼 뒤 시장 목표가 미세하게 작아진다 → 1e-4 이내
    err = float((c / b - 1).abs().max())
    assert err < 1e-4, err
    # 낙폭 제어는 결과를 바꾸되 미래를 보지 않는다: 제어 함수에 넘어가는 자산 이력 길이 확인
    seen = []
    def spy(gi, eq, ctx):
        seen.append((gi, len(eq)))
        return ctl_drawdown(((0.1, 0.5),))(gi, eq, ctx)
    simulate_portfolio(panel, sw, "2015-01-01", "2016-12-31", 5, 0, control=spy, ctx=make_ctx(panel))
    p0 = panel.dates.searchsorted(pd.Timestamp("2015-01-01")) - 1
    assert all(n == gi - p0 + 1 for gi, n in seen), "제어 함수는 t일까지의 자산만 봐야 함"
    print("all portfolio checks passed")


if __name__ == "__main__":
    main()
