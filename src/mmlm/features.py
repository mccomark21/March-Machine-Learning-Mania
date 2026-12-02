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


def _team_game_rows(d: pd.DataFrame) -> pd.DataFrame:
    """Return two rows per box score: one from the view of each team."""
    stats = ["Score", "FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "TO"]
    views = []
    for us, them in (("W", "L"), ("L", "W")):
        v = pd.DataFrame(
            {"TeamID": d[f"{us}TeamID"].to_numpy(), "OppID": d[f"{them}TeamID"].to_numpy()}
        )
        for s in stats:
            v[s] = d[f"{us}{s}"].to_numpy()
            v[f"o{s}"] = d[f"{them}{s}"].to_numpy()
        v["NumOT"] = d.NumOT.to_numpy()
        loc = d.WLoc.map({"H": 1.0, "A": -1.0, "N": 0.0}).to_numpy()
        v["home"] = loc if us == "W" else -loc
        views.append(v)
    rows = pd.concat(views, ignore_index=True)
    # Possessions: the mean of the two team estimates, FGA - OR + TO + 0.475 * FTA.
    own = rows.FGA - rows.OR + rows.TO + 0.475 * rows.FTA
    opp = rows.oFGA - rows.oOR + rows.oTO + 0.475 * rows.oFTA
    rows["poss"] = (own + opp) / 2.0
    return rows


BOX_COLS = [
    "off_eff",
    "def_eff",
    "net_eff",
    "tempo",
    "efg",
    "to_pct",
    "or_pct",
    "ftr",
    "opp_efg",
    "opp_to_pct",
    "opp_or_pct",
    "opp_ftr",
]


def box_score_stats(snap: SeasonSnapshot) -> pd.DataFrame:
    """Efficiency, tempo, and the four factors from the pre-cutoff box scores of the season.

    Returns an empty frame if the snapshot has no box scores.
    """
    d = snap.regular_season_detailed
    if d is None or d.empty:
        return pd.DataFrame(columns=BOX_COLS, dtype=float).rename_axis("TeamID")
    r = _team_game_rows(d)
    r["minutes"] = 40.0 + 5.0 * r.NumOT
    g = r.groupby("TeamID").sum(numeric_only=True)
    out = pd.DataFrame(index=g.index)
    out["off_eff"] = 100.0 * g.Score / g.poss
    out["def_eff"] = 100.0 * g.oScore / g.poss
    out["net_eff"] = out.off_eff - out.def_eff
    out["tempo"] = 40.0 * g.poss / g.minutes
    out["efg"] = (g.FGM + 0.5 * g.FGM3) / g.FGA
    out["to_pct"] = g.TO / g.poss
    out["or_pct"] = g.OR / (g.OR + g.oDR)
    out["ftr"] = g.FTA / g.FGA
    out["opp_efg"] = (g.oFGM + 0.5 * g.oFGM3) / g.oFGA
    out["opp_to_pct"] = g.oTO / g.poss
    out["opp_or_pct"] = g.oOR / (g.oOR + g.DR)
    out["opp_ftr"] = g.oFTA / g.oFGA
    return out.rename_axis("TeamID")


def _ridge_ratings(
    team: np.ndarray, opp: np.ndarray, home: np.ndarray, target: np.ndarray, alpha: float
) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    """Solve target = off[team] - def[opp] + h * home + c with a small ridge penalty.

    Return the team index, the offense ratings, and the defense ratings.
    """
    teams = pd.Index(np.union1d(team, opp))
    n = len(teams)
    i, j = teams.get_indexer(team), teams.get_indexer(opp)
    a = np.zeros((len(target), 2 * n + 2))
    rows = np.arange(len(target))
    a[rows, i] = 1.0
    a[rows, n + j] = -1.0
    a[:, 2 * n] = home
    a[:, 2 * n + 1] = 1.0
    reg = np.full(2 * n + 2, alpha)
    # A tiny penalty keeps the system solvable when no game has a home team.
    reg[2 * n :] = 1e-6
    coef = np.linalg.solve(a.T @ a + np.diag(reg), a.T @ target)
    return teams, coef[:n], coef[n : 2 * n]


def adjusted_ratings(snap: SeasonSnapshot, alpha: float = 1.0) -> pd.DataFrame:
    """Opponent-adjusted ratings from the pre-cutoff games of the season.

    - `adj_margin`: a ridge fit of the point margin on team, opponent, and home court.
    - `adj_off`, `adj_def`, `adj_net`: a ridge fit of points per 100 possessions on the
      offense, the defense, and home court. These need box scores.
    """
    g = snap.regular_season
    out = pd.DataFrame(columns=["adj_margin"], dtype=float)
    if len(g):
        loc = g.WLoc.map({"H": 1.0, "A": -1.0, "N": 0.0}).to_numpy()
        team = np.concatenate([g.WTeamID, g.LTeamID])
        opp = np.concatenate([g.LTeamID, g.WTeamID])
        home = np.concatenate([loc, -loc])
        margin = (g.WScore - g.LScore).to_numpy().astype(float)
        # Each view gets half the margin, so that off + def gives the full margin.
        target = np.concatenate([margin, -margin]) / 2.0
        teams, o, dfn = _ridge_ratings(team, opp, home, target, alpha)
        out = pd.DataFrame({"adj_margin": o + dfn}, index=teams)
    d = snap.regular_season_detailed
    if d is not None and not d.empty:
        r = _team_game_rows(d)
        per100 = 100.0 * r.Score.to_numpy() / r.poss.to_numpy()
        teams, o, dfn = _ridge_ratings(
            r.TeamID.to_numpy(), r.OppID.to_numpy(), r.home.to_numpy(), per100, alpha
        )
        eff = pd.DataFrame({"adj_off": o, "adj_def": -dfn, "adj_net": o + dfn}, index=teams)
        out = pd.concat([out, eff], axis=1)
    return out.rename_axis("TeamID")


MASSEY_SYSTEMS = ("POM", "SAG", "MOR", "WLK")
MASSEY_COLS = ["massey_median", *[f"rank_{s}" for s in MASSEY_SYSTEMS]]


def massey_ranks(snap: SeasonSnapshot) -> pd.DataFrame:
    """The last pre-tournament Massey ordinal of each ranking system for season S.

    Returns the median rank over all systems and the rank of each system in MASSEY_SYSTEMS.
    Returns an empty frame if the snapshot has no rankings (the women's data).
    """
    empty = pd.DataFrame(columns=MASSEY_COLS, dtype=float).rename_axis("TeamID")
    m = snap.massey
    if m is None:
        return empty
    m = m[m.Season == snap.season]
    if m.empty:
        return empty
    last = m.groupby("SystemName").RankingDayNum.transform("max")
    m = m[m.RankingDayNum == last]
    wide = m.pivot_table(index="TeamID", columns="SystemName", values="OrdinalRank")
    out = pd.DataFrame({"massey_median": wide.median(axis=1)})
    for s in MASSEY_SYSTEMS:
        out[f"rank_{s}"] = wide[s] if s in wide else np.nan
    return out.rename_axis("TeamID")


# Points per win over an opponent of each seed tier, from the 1st-place 2026 write-up.
# The write-up also gives 2 points for an NIT or WBIT team. The snapshot does not hold the
# secondary-tournament teams, so that tier is left out: such an opponent gets the
# unseeded value.
QUALITY_WIN_POINTS = {"top4": 6.0, "seeded": 4.0, "other": 0.25}


def quality_win_points(snap: SeasonSnapshot) -> pd.DataFrame:
    """Sum of opponent-quality points over the pre-cutoff wins of each team in season S.

    A win over a team with seed 1-4 of season S gives 6 points. A win over another seeded
    team gives 4. A win over an unseeded team gives 0.25. A team with no win gets 0.
    """
    g = snap.regular_season
    seeds = snap.seeds
    seed = pd.Series(seeds.Seed.str[1:3].astype(float).to_numpy(), index=seeds.TeamID)
    opp_seed = seed.reindex(g.LTeamID.to_numpy()).to_numpy()
    pts = np.where(
        np.isnan(opp_seed),
        QUALITY_WIN_POINTS["other"],
        np.where(opp_seed <= 4, QUALITY_WIN_POINTS["top4"], QUALITY_WIN_POINTS["seeded"]),
    )
    teams = np.unique(np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()]))
    total = pd.Series(pts, index=g.WTeamID.to_numpy()).groupby(level=0).sum()
    out = total.reindex(teams, fill_value=0.0).astype(float)
    return pd.DataFrame({"qw_pts": out.to_numpy()}, index=pd.Index(teams, name="TeamID"))
