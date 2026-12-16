# quant-timing

A backtest platform for strategies that dynamically shift allocation between
equity indices and cash. It generates or downloads daily bars for nine indices,
checks their quality, runs them through simulators that model execution, costs
and interest, and searches parameter grids split into development and
validation periods. Every run records how it was produced.

## Install and run

```
pip install -r requirements.txt

python -m qtiming data synth     # prepare data offline (or: data fetch, needs internet)
python -m qtiming data check     # data quality report
python -m qtiming test           # engine and portfolio checks
python -m qtiming list           # what can be run
python -m qtiming run baseline   # the baseline strategy
```

`baseline` takes about 10 seconds. `overlay`, `leverage` and
`portfolio-control` are grid searches and take one to two minutes each; `list`
marks them as slow.

## Layout

```
qtiming/
  config.py       every number that defines how a backtest is run
  signals.py      signal construction and thresholding
  engine.py       single-market simulator and performance metrics
  portfolio.py    combined multi-market simulator, control rules injected as functions
  runstore.py     run directories and their manifests
  cli.py          the command line, driven by the registry
  data/           market data: fetch (online), synth (offline), quality, loading
  experiments/    named studies, registered so the CLI can find them
tests/            checks that run against the data on disk
```

| Experiment | What it asks |
|---|---|
| `baseline` | Does raising the equity weight in high-volatility regimes beat the index? 20-day volatility and 40-day Bollinger width, `--exec close` for a robustness check |
| `bounds` | Oracle upper bound: how accurately would drawdowns have to be called to reach +4pp without leverage? |
| `overlay` | Grid over base weights 50-100% with trend filters layered on, still without leverage |
| `leverage` | Per-market leverage grid. Its combined figures are an approximation, superseded by `portfolio-control` |
| `portfolio-control` | One account across all nine markets, with portfolio-level drawdown control, across stress (2008-14), dev and val |

Adding an experiment means writing one module under `qtiming/experiments/` and
decorating its entry point with `@register`. Nothing else changes: the CLI
lists it, parses its options and gives it a run directory.

## Runs and reproducibility

Each run writes `results/<experiment>/<timestamp>/` holding its CSVs and a
`manifest.json` with the parameters, the full configuration, the git commit and
whether the tree was dirty, and the Python, numpy and pandas versions. A
`LATEST` file in the parent points at the most recent one. A result you cannot
trace back to a commit and a config is not reproducible, and this is the
cheapest way to keep that honest.

`data/` and `results/` are regenerable and are not tracked.

## Where this is going

What exists today is the spine: data in, a simulator that models execution and
financing honestly, grid searches split into development and validation, and a
run directory that records how each result was produced. The parts below are
deliberately not built yet. Each one names the bar that decides when it is
done, because a backtest that cannot be checked against something is just a
number.

**1. A dashboard you can actually look at.** Results are CSVs and console
tables right now, which is the wrong shape for reading equity curves. A
localhost page serving a run directory: equity, drawdown and exposure per
market and for the combined portfolio, plus a side-by-side comparison of two
runs.
*Done when* any run directory opens in a browser and renders those three
series for all nine markets and the portfolio, and two runs can be diffed in
one view.

**2. Parity with a trusted reference.** The engine's correctness currently
rests on its own unit checks. `vectorbt` and `backtrader` model the same
mechanics and are the obvious things to check against, subject to whether the
package mirror in the target environment carries them.
*Done when* for a fixed signal and cost model the engine's trade list and
equity curve match a reference engine on all nine markets within a stated
tolerance, and every remaining difference is explained rather than tolerated.

**3. Determinism and no-look-ahead as properties, not examples.** The existing
checks assert specific cases. The pandas finding under Known issues shows how
quietly a dependency can move a number.
*Done when* identical inputs give byte-identical outputs across the supported
numpy and pandas range, and a randomized test asserts that perturbing data
after day t never changes any output on or before day t.

**4. One strategy registry.** The target-weight builders still live inside the
experiments that use them (`overlay`, `leverage`, `portfolio_control`), behind
three different signatures. Signals, controls and experiments are already
registered by name; strategies are the piece that is missing.
*Done when* strategies are listed and selected by name, and the grid searches
are expressed as a strategy name plus parameters.

**5. Walk-forward selection.** Candidates are chosen on one fixed development
window, which is a single draw. Rolling re-selection would make the reported
validation figure genuinely out of sample.
*Done when* selection runs on a rolling window and the reported result is
assembled only from periods that were out of sample at the time of selection.

**6. Parallel grid search.** The grids take one to two minutes each on one
core and will not stay that small.
*Done when* the slowest grid runs inside a stated wall-clock budget on four
cores, with a measured speedup and results identical to the serial run.

**7. A tolerance derived from the cost model.** See Known issues: the `1e-4` in
`tests/test_portfolio.py` was fitted to one dataset and has 23% headroom.
*Done when* the bound follows from the cost rate and the number of markets,
holds on both real and synthetic data, and still fails when the
sequential-execution artifact is genuinely wrong.

**8. A cross-section, not just indices.** The natural extension is single-stock
multi-factor work: value, momentum and quality over a survivorship-free
universe with a conservative disclosure lag. Offline, that means extending the
synthetic generator from nine independent series to a correlated cross-section
with real factor structure, which is the harder half of the problem.
*Done when* the generator produces a cross-section whose factor premia and
correlation structure match stated targets, point-in-time correctness is
tested, and the factor pipeline reports on the same dev/val split as the index
work.

## What the simulator models

- Signals are computed from data through day t's close and **executed on day t+1** (no look-ahead)
- Execution is at the open. **For markets and years where the open cannot be trusted, it falls back to the day t+1 close**, which is the conservative choice
- Share counts are **held constant between rebalances**, so weights drift with the market, as they would in a real account
- Transaction cost of 0.1% one way, including the initial entry
- Cash earns 3% a year, borrowing costs 5% a year, both compounded on calendar days
- When borrowing is allowed, a drawdown pushes realized leverage above target, and the account is marked bankrupt once equity reaches zero

## Data

### Offline (`qtiming/data/synth.py`)

Log returns come from GARCH(1,1) with Student-t innovations plus jumps, and
OHLCV is constructed from them. The generator is **calibrated to the stylized
facts of the real indices (2000-2026)**: the targets are annualized volatility
of 0.156-0.242 and daily log-return kurtosis of 4.9-15.3, and each market's
parameters and target are recorded in the `PARAMS` comments in `data/synth.py`.

It also reproduces the defects documented below - unreliable opens, missing
volume, different start dates per market - so `data/quality.py` and the engine's
close-execution fallback both exercise their real code paths.

**This is not real market data.** It exists to run the pipeline, the engine and
the checks; strategy returns computed on it are not meaningful.

### Online (`qtiming/data/fetch.py`) - limitations found when collecting

- KOSPI200: Naver Finance, **starting 2006-01-03**. Yahoo has no history for it, which is why threshold fitting uses 2006-2014
- The other eight: direct calls to the Yahoo chart API. yfinance 0.2.57 hits rate limits and is not used
- Nifty50 starts in 2007-09
- **Unreliable opens**: FTSE100 (nearly the whole span), ASX200 (most years from 2012) and S&P500 (2000-2005) report an open equal to the previous close. When the share of open==prev_close or open==close exceeds 20% in a year, that year **falls back to next-day close execution**
- **Missing volume**: ASX200 is mostly empty; Nikkei, Hang Seng and Taiwan are empty for 2000-2001 (2002); India for 2007-2012
- **KOSPI200 in 2026**: a high of 1477 on 2026-06-22 and 724 on 11-25, a 51% fall, with several daily moves of 10-20%. The worst validation-period drawdown comes from this stretch. Cross-check the raw series against KRX
- These are price indices. Dividends, currency, taxes and ETF tracking error are not modeled. The combined portfolio is equally weighted daily in local currency

## Known issues

**The last assertion in `tests/test_portfolio.py` fails on synthetic data.**

Two of the three assertions (`lo=1.2`, `lo=0.6`) have an error of **exactly
zero** on both real and synthetic data. The remaining one does not:

| Assertion | Real data | Synthetic | Tolerance |
|---|---|---|---|
| single vs combined (lo=1.0) | 2.97e-5 | 1.85e-5 | 1e-4 |
| **two markets vs one** | **7.68e-5** | **1.20e-4** | **1e-4** |

This is an artifact of executing markets sequentially: the later market's
target weight is reduced by the earlier market's transaction cost. The `1e-4`
tolerance was **fitted to one S&P500 dataset and has only 23% headroom**, so a
modest increase in turnover breaks it. It should be a bound derived from the
cost rate, not a constant tuned to one dataset.

**Results are not identical across pandas versions.**

`requirements.txt` allows `pandas>=2.2`, but pandas 3.0 removed the implicit
`fill_method="pad"` from `Series.pct_change()`. `data/quality.py` calls it on raw
closes, which contain gaps, so `max_abs_ret` changes for any market-year with a
missing close: on pandas 2.2.2 a gap produces one large multi-day return, while
on pandas 3.1.2 it is NaN and drops out. Measured across the nine markets,
5 of 230 market-years differ (for example nikkei225 2001: 0.075 vs 0.066), and
all 5 are years with missing closes. Everything else differs only at float
epsilon (under 1e-15), so the engine and the strategy results are unaffected.

The pandas 3 behaviour is the correct one here - the old number was a multi-day
return reported as a daily move - but the pipeline should pin this rather than
inherit it from whichever pandas is installed.

## License

MIT. All code in this repository was written by me; no third-party code is
vendored in. The market data under `data/` was downloaded from Naver and
Yahoo, which does not grant redistribution rights, so it is not included here
(see `.gitignore`). To run without it, generate synthetic data with
`python -m qtiming data synth`.
