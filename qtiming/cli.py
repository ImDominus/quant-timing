"""Command line entry point.

    python -m qtiming list
    python -m qtiming run baseline --exec close
    python -m qtiming data synth --overwrite
    python -m qtiming data check

Experiments are not special-cased here: the registry supplies the names, the
one-line summaries and the options, so adding an experiment needs no change to
this file.
"""
from __future__ import annotations

import argparse
import sys
import traceback

from . import __version__, experiments, runstore
from .config import DEFAULT
from .data import DATA_DIR, available


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qtiming", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=f"qtiming {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list the experiments that are registered")

    run = sub.add_parser("run", help="run one experiment")
    run_sub = run.add_subparsers(dest="experiment", required=True)
    for name in experiments.names():
        exp = experiments.get(name)
        sp = run_sub.add_parser(name, help=exp.summary)
        for dest, spec in exp.params.items():
            spec = dict(spec)
            flags = spec.pop("flags", [f"--{dest.replace('_', '-')}"])
            sp.add_argument(*flags, dest=dest, **spec)

    sub.add_parser("test", help="run the engine and portfolio checks")

    data = sub.add_parser("data", help="prepare or inspect market data")
    data_sub = data.add_subparsers(dest="action", required=True)
    f = data_sub.add_parser("fetch", help="download real index bars (needs internet)")
    f.add_argument("--refresh", action="store_true", help="re-download everything")
    sy = data_sub.add_parser("synth", help="generate synthetic bars (works offline)")
    sy.add_argument("--seed", type=int, default=None, help="generator seed")
    sy.add_argument("--overwrite", action="store_true", help="overwrite existing CSVs")
    data_sub.add_parser("check", help="report data quality into a run directory")
    data_sub.add_parser("status", help="show which markets are on disk")
    return ap


def _cmd_list() -> int:
    for name in experiments.names():
        exp = experiments.get(name)
        mark = " (slow)" if exp.slow else ""
        print(f"  {name:<18} {exp.summary}{mark}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    exp = experiments.get(args.experiment)
    params = {d: getattr(args, d) for d in exp.params}
    if not available():
        print(f"no market data in {DATA_DIR}. Run: python -m qtiming data synth", file=sys.stderr)
        return 2
    run = runstore.start(exp.name, params, DEFAULT)
    print(f"[{exp.name}] -> {run.dir}")
    try:
        exp.fn(run, **params)
    except Exception:
        run.finish("failed")
        traceback.print_exc()
        return 1
    run.finish("ok")
    print(f"\n[{exp.name}] {run.manifest['duration_s']}s, wrote {len(run.manifest['outputs'])} "
          f"file(s) to {run.dir}")
    return 0


def _cmd_test() -> int:
    """Run the checks in `tests/`. They assert against the real data on disk,
    so they are a smoke test of the whole stack, not just the pure functions."""
    import importlib
    failed = 0
    for mod in ("tests.test_engine", "tests.test_portfolio"):
        try:
            importlib.import_module(mod).main()
        except AssertionError as e:
            failed += 1
            print(f"FAIL {mod}: {e}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_data(args: argparse.Namespace) -> int:
    from .data import fetch, quality, synth
    if args.action == "fetch":
        fetch.main(refresh=args.refresh)
    elif args.action == "synth":
        synth.main(seed=args.seed if args.seed is not None else synth.DEFAULT_SEED,
                   overwrite=args.overwrite)
    elif args.action == "check":
        run = runstore.start("data-quality", {}, DEFAULT)
        print(f"[data-quality] -> {run.dir}")
        quality.main(run)
        run.finish("ok")
        print(f"\n[data-quality] wrote {run.dir / 'data_quality.csv'}")
    elif args.action == "status":
        have = set(available())
        for k in sorted(set(have) | set(_all_markets())):
            print(f"  {'present' if k in have else 'missing':<8} {k}")
        print(f"\n  {DATA_DIR}")
    return 0


def _all_markets():
    from .data import MARKETS
    return MARKETS


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "list":
        return _cmd_list()
    if args.cmd == "run":
        return _cmd_run(args)
    if args.cmd == "test":
        return _cmd_test()
    if args.cmd == "data":
        return _cmd_data(args)
    return 1
