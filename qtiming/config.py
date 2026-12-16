"""Central configuration.

Every number that defines "how the backtest is run" lives here, so a run can be
described by one object and recorded in its manifest. Modules keep these as
defaults, so calling them without a config reproduces the historical behaviour.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

TRADING_DAYS = 252


@dataclass(frozen=True)
class Costs:
    """Trading frictions, as decimal fractions per year unless noted."""
    one_way: float = 0.001        # transaction cost per side
    cash_rate: float = 0.03       # earned on positive cash
    borrow_rate: float = 0.05     # paid on negative cash


@dataclass(frozen=True)
class Periods:
    """The train / development / validation split, plus a stress window.

    Candidates are chosen on `dev` only. `val` is reported, never selected on.
    `stress` overlaps the training window, so it is for reference.
    """
    train: tuple = ("2000-01-01", "2014-12-31")
    stress: tuple = ("2008-01-01", "2014-12-31")
    dev: tuple = ("2015-01-01", "2021-12-31")
    val: tuple = ("2022-01-01", None)

    @property
    def segments(self) -> dict:
        return {"dev": self.dev, "val": self.val}

    @property
    def segments_with_stress(self) -> dict:
        return {"stress": self.stress, "dev": self.dev, "val": self.val}


@dataclass(frozen=True)
class Config:
    costs: Costs = field(default_factory=Costs)
    periods: Periods = field(default_factory=Periods)

    rebalance_every: int = 5          # trading days between signal refreshes
    offsets: tuple = (0, 1, 2, 3, 4)  # rebalancing start days, averaged over
    quantile: float = 0.8             # signal threshold percentile
    min_history: int = 750            # trading days before an expanding threshold is used
    bad_open_ratio: float = 0.2       # share of suspect opens that condemns a year
    mdd_limits: tuple = (0.20, 0.25, 0.30, 0.40)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT = Config()
