"""Rule-based share of a team's usual production that is missing before Selection Sunday.

The builder uses only the player box scores and the games in the SeasonSnapshot.

1. The window is the last `window` games of the team. The baseline is every earlier game.
2. A player's share is his baseline total divided by the team's baseline total. A baseline
   game that he missed adds 0 to his total. Thus a player who left early has a small share.
   This is intended, because the team's season rating already holds most of his absence.
3. Only a regular counts: 5 or more baseline games, and 10 or more minutes per game played.
4. A player with any minutes in a game was present. Thus garbage-time rest is not an absence.
5. A missing or incomplete box is not an absence. The rule skips that game. The result is
   NaN if more than one window game has no box (or any, for a window of 1), or if the
   baseline has fewer than 10 boxes.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from mmlm.snapshot import SeasonSnapshot

MIN_BASELINE_BOXES = 10
MIN_GAMES_PLAYED = 5
MIN_MINUTES = 10.0


def missing_share(
    snap: SeasonSnapshot, window: int = 3, value: str = "Eff", partial_absence: bool = False
) -> pd.DataFrame:
    """Return the column `missing_share` (0 to 1, or NaN) for each team with a game.

    `value` is "Minutes" or "Eff" (points, rebounds, assists, steals, and blocks, minus
    missed shots and turnovers). A player counts if he missed every boxed window game. With
    `partial_absence`, each player counts in proportion to the window games he missed.
    """
    g = snap.regular_season
    games = pd.DataFrame(
        {
            "TeamID": np.concatenate([g.WTeamID, g.LTeamID]),
            "DayNum": np.concatenate([g.DayNum, g.DayNum]),
        }
    )
    teams = pd.Index(np.unique(games.TeamID), name="TeamID")
    out = pd.DataFrame({"missing_share": np.nan}, index=teams)
    box = snap.player_box
    if box is None or box.empty or games.empty:
        return out
    games = games.sort_values(["TeamID", "DayNum"])
    games["recent"] = games.groupby("TeamID").cumcount(ascending=False) < window
    boxed = games.merge(box[["TeamID", "DayNum"]].drop_duplicates(), on=["TeamID", "DayNum"])
    n_recent = boxed[boxed.recent].groupby("TeamID").size().reindex(teams, fill_value=0)
    n_base = boxed[~boxed.recent].groupby("TeamID").size().reindex(teams, fill_value=0)
    known = (n_recent >= max(1, window - 1)) & (n_base >= MIN_BASELINE_BOXES)

    box = box.merge(games, on=["TeamID", "DayNum"])
    keys = ["TeamID", "PlayerID"]
    p = (
        box[~box.recent]
        .groupby(keys)
        .agg(total=(value, "sum"), minutes=("Minutes", "sum"), played=("DayNum", "nunique"))
    )
    p["total"] = p.total.clip(lower=0.0)
    p["share"] = p.total / p.groupby(level="TeamID").total.transform("sum")
    seen = box[box.recent].groupby(keys).DayNum.nunique().reindex(p.index, fill_value=0)
    team = p.index.get_level_values("TeamID")
    if partial_absence:
        absent = 1.0 - seen.to_numpy() / n_recent.reindex(team).clip(lower=1).to_numpy()
    else:
        absent = (seen.to_numpy() == 0).astype(float)
    regular = (p.played >= MIN_GAMES_PLAYED) & (p.minutes / p.played >= MIN_MINUTES)
    lost = (p.share * absent).where(regular, 0.0).groupby(level="TeamID").sum()
    out["missing_share"] = lost.reindex(teams).where(known)
    return out


# The four variants, written down before any of them was scored.
VARIANTS = {
    "min3": partial(missing_share, window=3, value="Minutes"),
    "eff3": partial(missing_share, window=3, value="Eff"),
    "eff1": partial(missing_share, window=1, value="Eff"),
    "eff5_partial": partial(missing_share, window=5, value="Eff", partial_absence=True),
}
