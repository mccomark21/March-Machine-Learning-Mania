"""Rating feature builders: carryover Elo, ridge margin rating, and Massey ordinal aggregates.

Each builder takes one SeasonSnapshot and returns one row per TeamID. The carryover Elo
reads the complete earlier seasons from the snapshot (regular season and tournament) and the
pre-cutoff games of season S. It never sees a tournament game of season S.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mmlm.snapshot import SeasonSnapshot

ELO_MEAN = 1500.0
GAME_COLS = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc"]


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    carryover: float = 0.75  # Fraction of (rating - mean) that a team keeps between seasons.
    home_adv: float = 75.0  # Elo points for the home team.


# Tuned by `tune_elo` on the snapshot of the first backtest season (2015). The grid
# search used only games of seasons before 2015. See docs/wiki/experiments/ratings.md.
ELO_PARAMS = {
    "M": EloParams(k=20.0, carryover=0.9, home_adv=100.0),
    "W": EloParams(k=25.0, carryover=0.9, home_adv=100.0),
}


def _sorted_games(frames: list[pd.DataFrame]) -> pd.DataFrame:
    games = pd.concat([f[GAME_COLS] for f in frames], ignore_index=True)
    return games.sort_values(["Season", "DayNum"], kind="stable").reset_index(drop=True)


def run_elo(games: pd.DataFrame, p: EloParams) -> tuple[dict[int, float], np.ndarray]:
    """Run Elo over `games` in order. Return the final ratings and the pre-game P(winner wins).

    Between seasons, each rating moves toward the mean: r = mean + carryover * (r - mean).
    The update uses a margin-of-victory multiplier, ln(margin + 1) * 2.2 / (0.001 * d + 2.2),
    where d is the Elo edge of the winner (FiveThirtyEight form).
    """
    ratings: dict[int, float] = {}
    probs = np.empty(len(games))
    season = None
    cols = (games.Season, games.WTeamID, games.LTeamID, games.WScore, games.LScore, games.WLoc)
    for i, (s, w, lo, ws, ls, loc) in enumerate(zip(*cols, strict=True)):
        if s != season:
            if season is not None:
                for t, r in ratings.items():
                    ratings[t] = ELO_MEAN + p.carryover * (r - ELO_MEAN)
            season = s
        rw, rl = ratings.get(w, ELO_MEAN), ratings.get(lo, ELO_MEAN)
        adv = p.home_adv if loc == "H" else -p.home_adv if loc == "A" else 0.0
        d = rw + adv - rl
        expected_w = 1.0 / (1.0 + 10 ** (-d / 400.0))
        probs[i] = expected_w
        mult = np.log(max(ws - ls, 0) + 1.0) * 2.2 / max(0.001 * d + 2.2, 0.5)
        delta = p.k * mult * (1.0 - expected_w)
        ratings[w] = rw + delta
        ratings[lo] = rl - delta
    return ratings, probs


def elo_carryover(snap: SeasonSnapshot) -> pd.DataFrame:
    """Elo that carries over across seasons. Parameters come from ELO_PARAMS by gender."""
    p = ELO_PARAMS.get(snap.gender, EloParams())
    games = _sorted_games([snap.past_regular_season, snap.past_tourney, snap.regular_season])
    ratings, _ = run_elo(games, p)
    return pd.DataFrame({"elo_c": pd.Series(ratings, dtype=float)}).rename_axis("TeamID")


def tune_elo(
    snap: SeasonSnapshot, grid: list[EloParams], eval_seasons: int = 10
) -> list[tuple[EloParams, float]]:
    """Score each EloParams by log loss on the games of the last `eval_seasons` past seasons.

    Use only the earlier seasons of the snapshot, so the tuning never sees season S or later.
    Return (params, log loss) pairs, best first.
    """
    games = _sorted_games([snap.past_regular_season, snap.past_tourney])
    mask = (games.Season >= snap.season - eval_seasons).to_numpy()
    out = []
    for p in grid:
        _, probs = run_elo(games, p)
        q = np.clip(probs[mask], 1e-6, 1 - 1e-6)
        out.append((p, float(-np.mean(np.log(q)))))
    return sorted(out, key=lambda x: x[1])


def margin_rating(snap: SeasonSnapshot, alpha: float = 1.0, cap: float = 30.0) -> pd.DataFrame:
    """Opponent-adjusted margin rating from the pre-cutoff games of season S.

    Fit margin = r_winner - r_loser + h * home by ridge least squares. The margin is capped
    at `cap` points. The ratings have mean 0.
    """
    g = snap.regular_season
    if g.empty:
        return pd.DataFrame({"margin_rating": pd.Series(dtype=float)}).rename_axis("TeamID")
    teams = np.unique(np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()]))
    idx = {t: i for i, t in enumerate(teams)}
    n, m = len(g), len(teams)
    x = np.zeros((n, m + 1))
    rows = np.arange(n)
    x[rows, [idx[t] for t in g.WTeamID]] = 1.0
    x[rows, [idx[t] for t in g.LTeamID]] = -1.0
    x[:, m] = np.where(g.WLoc == "H", 1.0, np.where(g.WLoc == "A", -1.0, 0.0))
    y = np.minimum((g.WScore - g.LScore).to_numpy(dtype=float), cap)
    reg = alpha * np.eye(m + 1)
    reg[m, m] = 1e-6  # Almost no shrinkage on the home edge. Keeps a neutral-only season solvable.
    beta = np.linalg.solve(x.T @ x + reg, x.T @ y)
    r = beta[:m] - beta[:m].mean()
    return pd.DataFrame({"margin_rating": r}, index=pd.Index(teams, name="TeamID"))


MASSEY_SYSTEMS = ("POM", "MAS", "MOR", "WLK", "DOL", "COL", "WOL", "RTH", "DOK")


def massey_aggregate(snap: SeasonSnapshot) -> pd.DataFrame:
    """Mean and median of log rank over MASSEY_SYSTEMS, from the last pre-cutoff ranking.

    The snapshot already drops rows with RankingDayNum >= ranking_cutoff (134), so the last
    ranking has RankingDayNum <= 133. A gender with no ranking file gets an empty frame, and
    the model fills 0.
    """
    empty = pd.DataFrame(
        {"massey_mean": pd.Series(dtype=float), "massey_median": pd.Series(dtype=float)}
    ).rename_axis("TeamID")
    m = snap.massey
    if m is None:
        return empty
    m = m[(m.Season == snap.season) & m.SystemName.isin(MASSEY_SYSTEMS)]
    if m.empty:
        return empty
    last = m.sort_values("RankingDayNum").groupby(["SystemName", "TeamID"]).tail(1)
    last = last.assign(log_rank=np.log(last.OrdinalRank.astype(float)))
    agg = last.groupby("TeamID").log_rank.agg(["mean", "median"])
    return agg.rename(columns={"mean": "massey_mean", "median": "massey_median"})


@dataclass(frozen=True)
class MarginParams:
    """Settings of the tuned margin rating (`margin_rating_v2`).

    alpha: ridge strength on the team ratings.
    cap: the largest margin that a game counts with (points, or points per 100 possessions).
    half_life: weight of a game = 0.5 ** ((cutoff - DayNum) / half_life). None: equal weights.
    per_poss: use the margin per 100 possessions from the box scores.
    split: fit offense and defense ratings on points scored, not one rating on margin.
    """

    alpha: float = 1.0
    cap: float = 30.0
    half_life: float | None = None
    per_poss: bool = False
    split: bool = False


def _possessions(d: pd.DataFrame) -> np.ndarray:
    """Mean possessions of the two teams: FGA - OR + TO + 0.475 * FTA."""
    w = d.WFGA - d.WOR + d.WTO + 0.475 * d.WFTA
    lo = d.LFGA - d.LOR + d.LTO + 0.475 * d.LFTA
    return ((w + lo) / 2.0).to_numpy(dtype=float)


def _ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float, free: int) -> np.ndarray:
    """Weighted ridge least squares. The last `free` columns get almost no shrinkage."""
    k = x.shape[1]
    reg = alpha * np.eye(k)
    for j in range(k - free, k):
        reg[j, j] = 1e-6
    xw = x * w[:, None]
    return np.linalg.solve(xw.T @ x + reg, xw.T @ y)


def margin_rating_v2(snap: SeasonSnapshot, p: MarginParams, name: str) -> pd.DataFrame:
    """Opponent-adjusted margin rating from the pre-cutoff games of season S, with settings p.

    Without p.split, return one column `name`: the ridge fit of
    margin = r_winner - r_loser + h * home. With p.split, return `name`_off and `name`_def:
    the ridge fit of points = c + off_team - def_opponent + h * home over both teams of each
    game. The ratings have mean 0.
    """
    cols = [f"{name}_off", f"{name}_def"] if p.split else [name]
    g = snap.regular_season_detailed if p.per_poss else snap.regular_season
    if g is None or g.empty:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in cols}).rename_axis("TeamID")
    teams = np.unique(np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()]))
    idx = {t: i for i, t in enumerate(teams)}
    n, m = len(g), len(teams)
    wi = np.array([idx[t] for t in g.WTeamID])
    li = np.array([idx[t] for t in g.LTeamID])
    home = np.where(g.WLoc == "H", 1.0, np.where(g.WLoc == "A", -1.0, 0.0))
    scale = 100.0 / _possessions(g) if p.per_poss else np.ones(n)
    wt = np.ones(n)
    if p.half_life is not None:
        wt = 0.5 ** ((snap.cutoff - g.DayNum.to_numpy(dtype=float)) / p.half_life)
    rows = np.arange(n)
    if not p.split:
        x = np.zeros((n, m + 1))
        x[rows, wi] = 1.0
        x[rows, li] = -1.0
        x[:, m] = home
        y = np.minimum((g.WScore - g.LScore).to_numpy(dtype=float) * scale, p.cap)
        beta = _ridge(x, y, wt, p.alpha, free=1)
        r = beta[:m] - beta[:m].mean()
        return pd.DataFrame({name: r}, index=pd.Index(teams, name="TeamID"))
    # Two rows per game: the points of the winner, then the points of the loser.
    x = np.zeros((2 * n, 2 * m + 2))
    x[rows, wi] = 1.0
    x[rows, m + li] = -1.0
    x[n + rows, li] = 1.0
    x[n + rows, m + wi] = -1.0
    x[:, 2 * m] = np.concatenate([home, -home]) / 2.0
    x[:, 2 * m + 1] = 1.0
    w_pts = g.WScore.to_numpy(dtype=float) * scale
    l_pts = g.LScore.to_numpy(dtype=float) * scale
    # Move both scores toward their mean, so that the margin of the game is at most p.cap.
    mid = (w_pts + l_pts) / 2.0
    half = np.minimum(w_pts - l_pts, p.cap) / 2.0
    pts = np.concatenate([mid + half, mid - half])
    beta = _ridge(x, pts, np.concatenate([wt, wt]), p.alpha, free=2)
    off = beta[:m] - beta[:m].mean()
    dfn = beta[m : 2 * m] - beta[m : 2 * m].mean()
    return pd.DataFrame({cols[0]: off, cols[1]: dfn}, index=pd.Index(teams, name="TeamID"))


def massey_log_mean(snap: SeasonSnapshot) -> pd.DataFrame:
    """Only the `massey_log_mean` column: the mean log rank of `massey_aggregate`.

    The name differs from `massey_median`, so that this builder can join `massey_ranks`.
    """
    agg = massey_aggregate(snap)
    return agg[["massey_mean"]].rename(columns={"massey_mean": "massey_log_mean"})
