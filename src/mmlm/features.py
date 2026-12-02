"""Team feature builders. Each builder takes a SeasonSnapshot and returns one row per TeamID."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from mmlm.snapshot import SeasonSnapshot

FeatureBuilder = Callable[[SeasonSnapshot], pd.DataFrame]


def seed_number(snap: SeasonSnapshot) -> pd.DataFrame:
    """Seed number 1-16. Example: W01 gives 1, X16a gives 16."""
    seeds = snap.seeds
    seeds["seed"] = seeds.Seed.str[1:3].astype(int)
    return seeds.set_index("TeamID")[["seed"]]


def elo(snap: SeasonSnapshot, k: float = 20.0, home_adv: float = 100.0) -> pd.DataFrame:
    """Elo rating from the pre-cutoff games of the season. Every team starts at 1500."""
    games = snap.regular_season.sort_values(["DayNum"])
    ratings: dict[int, float] = {}
    for w, lo, loc in zip(games.WTeamID, games.LTeamID, games.WLoc, strict=True):
        rw, rl = ratings.get(w, 1500.0), ratings.get(lo, 1500.0)
        adv = home_adv if loc == "H" else -home_adv if loc == "A" else 0.0
        expected_w = 1.0 / (1.0 + 10 ** ((rl - rw - adv) / 400.0))
        ratings[w] = rw + k * (1.0 - expected_w)
        ratings[lo] = rl - k * (1.0 - expected_w)
    return pd.DataFrame({"elo": pd.Series(ratings, dtype=float)}).rename_axis("TeamID")


def mean_margin(snap: SeasonSnapshot) -> pd.DataFrame:
    """Mean point margin per game over the pre-cutoff games of the season."""
    g = snap.regular_season
    margin = g.WScore - g.LScore
    rows = pd.concat(
        [
            pd.DataFrame({"TeamID": g.WTeamID, "margin": margin}),
            pd.DataFrame({"TeamID": g.LTeamID, "margin": -margin}),
        ]
    )
    return rows.groupby("TeamID")[["margin"]].mean()


def build_team_features(snap: SeasonSnapshot, builders: list[FeatureBuilder]) -> pd.DataFrame:
    """Join the output of every builder on TeamID. Missing values become NaN."""
    out = pd.concat([b(snap) for b in builders], axis=1)
    out.index.name = "TeamID"
    return out


def pair_features(team_feats: pd.DataFrame, low: np.ndarray, high: np.ndarray) -> pd.DataFrame:
    """Difference features for each pair: value(low TeamID) minus value(high TeamID)."""
    a = team_feats.reindex(low).to_numpy()
    b = team_feats.reindex(high).to_numpy()
    return pd.DataFrame(a - b, columns=[f"{c}_diff" for c in team_feats.columns])
