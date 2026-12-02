"""Synthetic Kaggle-shaped data. The tests do not need the real competition files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmlm.config import load_config
from mmlm.data import RawData

CUTOFF = 133


def make_raw(gender: str, seasons: list[int], seed: int = 0) -> RawData:
    """Build random games. Team strength decides most results, so a model can learn."""
    rng = np.random.default_rng(seed)
    base = 1101 if gender == "M" else 3101
    teams = np.arange(base, base + 32)
    strength = dict(zip(teams, rng.normal(0, 10, len(teams)), strict=True))
    rs, tourney, seeds = [], [], []
    for s in seasons:
        for day in range(10, 140, 2):  # Includes rows on and after the cutoff day.
            a, b = rng.choice(teams, 2, replace=False)
            diff = strength[a] - strength[b] + rng.normal(0, 8)
            w, lo = (a, b) if diff > 0 else (b, a)
            rs.append((s, day, w, 70 + abs(int(diff)), lo, 70, "N", 0))
        ranked = sorted(teams, key=lambda t: -strength[t])
        for i, t in enumerate(ranked[:16]):
            seeds.append((s, f"W{i + 1:02d}", t))
        for day in range(136, 152):
            a, b = rng.choice(ranked[:16], 2, replace=False)
            diff = strength[a] - strength[b] + rng.normal(0, 8)
            w, lo = (a, b) if diff > 0 else (b, a)
            tourney.append((s, day, w, 75, lo, 60, "N", 0))
    cols = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"]
    return RawData(
        gender=gender,
        regular_season=pd.DataFrame(rs, columns=cols),
        tourney=pd.DataFrame(tourney, columns=cols),
        seeds=pd.DataFrame(seeds, columns=["Season", "Seed", "TeamID"]),
    )


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def raws(cfg):
    seasons = list(range(cfg.backtest["first_season"], cfg.year + 1))
    return {"M": make_raw("M", seasons, 1), "W": make_raw("W", seasons, 2)}
