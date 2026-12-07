"""Match the ESPN player box scores to Kaggle regular-season games.

Run: `uv run --group market python -I -m mmlm.player_box`. The input files are
`data/external/espn_player_box/<mens|womens>/player_box_<season>.parquet`, from the
sportsdataverse-data GitHub releases. The output is the `player_box` file of each gender in
the config. Git ignores both. Do not commit or share player-level data.

Each output row is one player who played in one team game. Season, DayNum, and TeamID come
from the matched Kaggle game, not from ESPN. A tournament game has no match, because only
the regular-season file is matched.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mmlm.config import REPO_ROOT, load_config

SOURCE_DIR = REPO_ROOT / "data" / "external" / "espn_player_box"
FOLDERS = {"M": "mens", "W": "womens"}
ADD = ["points", "rebounds", "assists", "steals", "blocks"]
SHOTS = ["field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted"]
KEYS = ["game_id", "game_date", "team_id", "opponent_team_id", "team_score", "opponent_team_score"]
COLUMNS = [*KEYS, "athlete_id", "minutes", "turnovers", *ADD, *SHOTS]
OUT_COLUMNS = ["Season", "DayNum", "TeamID", "PlayerID", "Minutes", "Eff"]
# A team box is usable if its minutes are within this share of 5 * (40 + 5 * overtimes).
MINUTES_TOLERANCE = 0.1


def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Return two rows per Kaggle game, one from the view of each team."""
    cols = ["Season", "DayNum", "TeamID", "Score", "OppID", "OppScore", "NumOT"]
    views = [
        games[["Season", "DayNum", f"{a}TeamID", f"{a}Score", f"{b}TeamID", f"{b}Score", "NumOT"]]
        for a, b in (("W", "L"), ("L", "W"))
    ]
    return pd.concat([v.set_axis(cols, axis=1) for v in views], ignore_index=True)


def map_teams(espn: pd.DataFrame, kaggle: pd.DataFrame) -> dict[int, int]:
    """Map ESPN team_id to Kaggle TeamID by votes. No team name is necessary.

    A vote is a team game with the same day and the same two scores in both sources. A team
    needs 5 votes or more, and its first choice needs more than half of them.
    """
    v = espn.merge(
        kaggle,
        left_on=["day", "team_score", "opponent_team_score"],
        right_on=["DayNum", "Score", "OppScore"],
    )
    n = v.groupby(["team_id", "TeamID"]).size().rename("n").reset_index()
    n["share"] = n.n / n.groupby("team_id").n.transform("sum")
    n = n[(n.n >= 5) & (n.share > 0.5)]
    return dict(zip(n.team_id, n.TeamID, strict=True))


def match_season(box: pd.DataFrame, games: pd.DataFrame, day_zero: pd.Timestamp) -> pd.DataFrame:
    """Return the output rows of one season. Leave out each team box with bad minutes."""
    kaggle = team_games(games)
    espn = box[KEYS].drop_duplicates(["game_id", "team_id"]).copy()
    espn["day"] = (pd.to_datetime(espn.game_date) - day_zero).dt.days
    ids = map_teams(espn, kaggle)
    espn["TeamID"], espn["OppID"] = espn.team_id.map(ids), espn.opponent_team_id.map(ids)
    m = espn.dropna(subset=["TeamID", "OppID"]).merge(kaggle, on=["TeamID", "OppID"])
    # A late game can have the next calendar day in one source.
    m["gap"] = (m.day - m.DayNum).abs()
    m = m[m.gap <= 1].sort_values("gap", kind="stable")
    m = m.drop_duplicates(["game_id", "team_id"]).drop_duplicates(["TeamID", "DayNum"])
    rows = box.drop(columns=[c for c in KEYS if c not in ("game_id", "team_id")])
    rows = rows[(rows.minutes > 0) & rows.athlete_id.notna()]
    rows = rows.drop_duplicates(["game_id", "team_id", "athlete_id"])
    rows = rows.merge(m, on=["game_id", "team_id"])
    total = rows.groupby(["game_id", "team_id"]).minutes.transform("sum")
    full = 5.0 * (40.0 + 5.0 * rows.NumOT)
    rows = rows[(total / full - 1.0).abs() <= MINUTES_TOLERANCE]
    stats = rows[[*ADD, *SHOTS, "turnovers"]].fillna(0.0)
    missed = (
        stats.field_goals_attempted
        - stats.field_goals_made
        + stats.free_throws_attempted
        - stats.free_throws_made
    )
    eff = stats[ADD].sum(axis=1) - missed - stats.turnovers
    out = rows.assign(Eff=eff, PlayerID=rows.athlete_id, Minutes=rows.minutes)[OUT_COLUMNS]
    return out.astype({"TeamID": int, "PlayerID": int}).sort_values(OUT_COLUMNS[:4])


def coverage(out: pd.DataFrame, games: pd.DataFrame, seeded: set[int]) -> dict[str, float]:
    """Share of games with two usable boxes, and share of tournament teams' usable boxes."""
    have = set(zip(out.TeamID, out.DayNum, strict=True))
    w = np.array([k in have for k in zip(games.WTeamID, games.DayNum, strict=True)])
    lo = np.array([k in have for k in zip(games.LTeamID, games.DayNum, strict=True)])
    tw, tl = games.WTeamID.isin(seeded).to_numpy(), games.LTeamID.isin(seeded).to_numpy()
    return {
        "games": len(games),
        "both_boxes": float((w & lo).mean()),
        "tourney_team_boxes": float(np.concatenate([w[tw], lo[tl]]).mean()),
    }


def main() -> None:
    cfg = load_config()
    for g, folder in FOLDERS.items():
        files = cfg.genders[g]
        games = pd.read_csv(cfg.raw_dir / files["regular_season"])
        seeds = pd.read_csv(cfg.raw_dir / files["seeds"])
        zero = pd.read_csv(cfg.raw_dir / f"{g}Seasons.csv").set_index("Season").DayZero
        frames = []
        for path in sorted((SOURCE_DIR / folder).glob("player_box_*.parquet")):
            s = int(path.stem.rsplit("_", 1)[1])
            k = games[games.Season == s]
            out = match_season(pd.read_parquet(path, columns=COLUMNS), k, pd.Timestamp(zero[s]))
            c = coverage(out, k, set(seeds[seeds.Season == s].TeamID))
            print(g, s, {a: round(b, 3) for a, b in c.items()}, "last day", out.DayNum.max())
            frames.append(out)
        target = Path(cfg.raw_dir / files["player_box"])
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_csv(target, index=False)


if __name__ == "__main__":
    main()
