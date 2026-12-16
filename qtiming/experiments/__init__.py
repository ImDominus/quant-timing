"""Experiment registry.

An experiment is a named study: it composes data, signals, strategies and the
simulators, prints a human-readable summary, and writes its tables into the run
directory it is handed. Registering it by name is what lets the CLI list and
launch experiments without knowing anything about them.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Callable

REGISTRY: dict[str, "Experiment"] = {}


@dataclass
class Experiment:
    name: str
    summary: str
    fn: Callable
    params: dict = field(default_factory=dict)
    slow: bool = False


def register(name: str, summary: str, params: dict | None = None, slow: bool = False):
    """Register an experiment under `name`.

    `params` maps a keyword argument of the function to argparse options, so
    the CLI can expose it without any per-experiment wiring.
    """
    def deco(fn):
        if name in REGISTRY:
            raise ValueError(f"experiment already registered: {name}")
        sig = inspect.signature(fn)
        first = next(iter(sig.parameters), None)
        if first != "run":
            raise TypeError(
                f"{fn.__module__}.{fn.__name__}: an experiment takes the run as its "
                f"first argument, named 'run', not {first!r}. Experiments shadow "
                f"short names like 'ctx' for their own use, so the name is checked here."
            )
        for dest in (params or {}):
            if dest not in sig.parameters:
                raise TypeError(f"{fn.__name__}: declared param {dest!r} is not an argument")
        REGISTRY[name] = Experiment(name, summary, fn, params or {}, slow)
        return fn
    return deco


def get(name: str) -> Experiment:
    if name not in REGISTRY:
        raise KeyError(f"unknown experiment: {name}. known: {', '.join(names())}")
    return REGISTRY[name]


def names() -> list[str]:
    return list(REGISTRY)


# Importing the modules is what populates the registry.
from . import baseline, bounds, leverage, overlay, portfolio_control  # noqa: E402,F401
