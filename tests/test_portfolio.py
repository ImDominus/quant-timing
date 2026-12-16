"""Checks for the combined simulator: with one market it must match the single-market engine."""
import numpy as np
import pandas as pd

from qtiming.data import load_market
from qtiming.engine import simulate
from qtiming.portfolio import align, build_panel, ctl_drawdown, make_ctx, simulate_portfolio
from qtiming.signals import vol_n


def main():
    df = load_market("sp500")
    sig = vol_n(df["Close"], 20)
    panel = build_panel({"sp500": df})
    # At a weight of exactly 1.0 the single-market engine trims the buy by the cost
    # (keeping cash >= 0) while the combined engine borrows a little, so they differ
    # by under 1e-4. Every other weight must match exactly.
    for lo, tol in ((1.2, 1e-12), (0.6, 1e-12), (1.0, 1e-4)):
        tgt = pd.Series(np.where(sig > sig.quantile(0.8), 2.0, lo), df.index)
        sw = align(panel, {"sp500": tgt})
        for off in range(5):
            a = simulate(df, tgt, "2015-01-01", "2021-12-31", 5, off, max_weight=2.0).equity
            b = simulate_portfolio(panel, sw, "2015-01-01", "2021-12-31", 5, off).equity
            assert float((a / b - 1).abs().max()) <= tol, (lo, off, a.iloc[-1], b.iloc[-1])
    # Two markets holding identical data must match a single market
    panel2 = build_panel({"a": df, "b": df})
    sw2 = align(panel2, {"a": tgt, "b": tgt})
    c = simulate_portfolio(panel2, sw2, "2015-01-01", "2021-12-31", 5, 0).equity
    b = simulate_portfolio(panel, sw, "2015-01-01", "2021-12-31", 5, 0).equity
    # Markets execute sequentially, so the earlier market’s cost shrinks the later
    # market’s target slightly -> within 1e-4
    err = float((c / b - 1).abs().max())
    assert err < 1e-4, err
    # Drawdown control changes the result but must not look ahead: check the length
    # of the equity history handed to the control function
    seen = []
    def spy(gi, eq, ctx):
        seen.append((gi, len(eq)))
        return ctl_drawdown(((0.1, 0.5),))(gi, eq, ctx)
    simulate_portfolio(panel, sw, "2015-01-01", "2016-12-31", 5, 0, control=spy, ctx=make_ctx(panel))
    p0 = panel.dates.searchsorted(pd.Timestamp("2015-01-01")) - 1
    assert all(n == gi - p0 + 1 for gi, n in seen), "the control function must only see equity through day t"
    print("all portfolio checks passed")


def test_portfolio():
    """pytest entry point; `main` is what the CLI calls."""
    main()


if __name__ == "__main__":
    main()
