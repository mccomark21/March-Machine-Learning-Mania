"""Map the ESPN men's point spreads to Kaggle TeamIDs and DayNums.

Only `mmlm.data` calls this module. It reads the schedule (teams, day, venue) from the
Kaggle games. It never reads a score, and its output does not depend on who won.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SPREAD_COLS = ["Season", "DayNum", "TeamA", "TeamB", "HomeA", "Spread"]

# ESPN names that MTeamSpellings.csv does not hold, mapped to a spelling that it holds.
# In this file, "Miami" is always the Florida school. The Ohio school is "Miami (OH)".
ALIASES = {
    "miami": "miami fl",
    "san josé state": "san jose state",
    "ul monroe": "ulm",
    "ut rio grande valley": "utrgv",
    "tarleton": "tarleton st",
    "queens university": "queens nc",
    "ualbany": "albany",
    "st. thomas - minnesota": "st thomas mn",
    "st. thomas-minnesota": "st thomas mn",
}


def read_spreads(path: Path) -> pd.DataFrame:
    """Read the men's rows that have a real line. ESPN rows without one hold a default 2.5."""
    d = pd.read_parquet(path)
    return d[(d.g == "mens") & d.game_spread_available].reset_index(drop=True)


def match_spreads(
    espn: pd.DataFrame, spellings: pd.DataFrame, seasons: pd.DataFrame, games: pd.DataFrame
) -> pd.DataFrame:
    """Return one row per Kaggle game that has a spread.

    Columns: Season, DayNum (from Kaggle), TeamA, TeamB, HomeA (1 if TeamA is at home, -1 if
    TeamB is at home, 0 at a neutral site), Spread (points by which the line favors TeamA).
    A spread matches a game of the same two teams at most one day apart. Two lines for one
    game, or two games for one line, keep only the closest date. A spread of exactly 0 is
    dropped, because 0 can mark a missing line. Teams outside the spellings are dropped.
    """
    ids = dict(zip(spellings.TeamNameSpelling, spellings.TeamID, strict=True))

    def team(names: pd.Series) -> pd.Series:
        return names.str.lower().replace(ALIASES).map(ids)

    zero = pd.to_datetime(seasons.set_index("Season").DayZero, format="%m/%d/%Y")
    e = pd.DataFrame(
        {
            "Season": espn.season.astype(int),
            "TeamA": team(espn.home_team_name),
            "TeamB": team(espn.away_team_name),
            "Spread": espn.home_team_spread.astype(float),
            "line_day": (pd.to_datetime(espn.game_date) - espn.season.map(zero)).dt.days,
        }
    ).dropna()
    e = e[e.Spread != 0].astype({"TeamA": int, "TeamB": int})
    e["line"] = np.arange(len(e))
    e["low"], e["high"] = e[["TeamA", "TeamB"]].min(axis=1), e[["TeamA", "TeamB"]].max(axis=1)
    k = pd.DataFrame(
        {
            "Season": games.Season.to_numpy(),
            "DayNum": games.DayNum.to_numpy(),
            "low": np.minimum(games.WTeamID, games.LTeamID).to_numpy(),
            "high": np.maximum(games.WTeamID, games.LTeamID).to_numpy(),
            # The TeamID of the home team, or 0 at a neutral site.
            "host": np.select(
                [games.WLoc == "H", games.WLoc == "A"], [games.WTeamID, games.LTeamID], 0
            ),
        }
    )
    m = e.merge(k, on=["Season", "low", "high"])
    m["gap"] = (m.DayNum - m.line_day).abs()
    m = m[m.gap <= 1].sort_values(["gap", "line"], kind="stable")
    m = m.drop_duplicates("line").drop_duplicates(["Season", "DayNum", "low", "high"])
    m["HomeA"] = np.select([m.host == m.TeamA, m.host == m.TeamB], [1, -1], 0)
    return m.sort_values(["Season", "DayNum", "low"])[SPREAD_COLS].reset_index(drop=True)
