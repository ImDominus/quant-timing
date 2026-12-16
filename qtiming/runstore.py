"""Run directories.

Every run writes into `results/<name>/<timestamp>/` together with a
`manifest.json` recording what produced it: the parameters, the configuration,
the git commit (and whether the tree was dirty), and the library versions. A
result you cannot trace back to a commit and a config is not reproducible, and
this is the cheapest way to keep that honest.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT, Config

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=Path(__file__).resolve().parents[1],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _provenance() -> dict:
    return {
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
        },
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
    }


@dataclass
class Run:
    name: str
    dir: Path
    manifest: dict = field(default_factory=dict)
    _t0: float = 0.0

    def save(self, df: pd.DataFrame, name: str, index: bool = False) -> Path:
        path = self.dir / f"{name}.csv"
        df.to_csv(path, index=index)
        self.manifest.setdefault("outputs", []).append(path.name)
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        self.manifest.setdefault("outputs", []).append(path.name)
        return path

    def finish(self, status: str = "ok") -> None:
        self.manifest["status"] = status
        self.manifest["finished"] = datetime.now().isoformat(timespec="seconds")
        self.manifest["duration_s"] = round(time.time() - self._t0, 1)
        (self.dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, default=str), encoding="utf-8")
        (self.dir.parent / "LATEST").write_text(self.dir.name + "\n", encoding="utf-8")


def start(name: str, params: dict | None = None, cfg: Config = DEFAULT,
          results_dir: Path | None = None) -> Run:
    root = (results_dir or RESULTS_DIR) / name
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    d = root / stamp
    d.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run": name,
        "params": params or {},
        "started": datetime.now().isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        **_provenance(),
        "outputs": [],
    }
    return Run(name=name, dir=d, manifest=manifest, _t0=time.time())


def latest(name: str, results_dir: Path | None = None) -> Path | None:
    """The directory of the most recent run of `name`, if there is one."""
    root = (results_dir or RESULTS_DIR) / name
    pointer = root / "LATEST"
    if pointer.exists():
        d = root / pointer.read_text(encoding="utf-8").strip()
        if d.is_dir():
            return d
    runs = sorted(p for p in root.glob("*") if p.is_dir())
    return runs[-1] if runs else None
