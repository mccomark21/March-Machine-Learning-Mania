"""Forward-only backtest. Scores Brier on actual NCAA tournament games.

To score season S, the default mode trains only on seasons before S. The opt-in mode
"loso" (leave one season out) also trains on seasons after S. No mode trains on season S.
`train_rows` enforces both rules and raises LeakError if a fold breaks them.
"""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mmlm.config import REPO_ROOT, CompetitionConfig
from mmlm.data import RawData
from mmlm.features import build_team_features, pair_features
from mmlm.snapshot import LeakError, make_snapshot
from mmlm.womens import gender_factory

RESULTS_CSV = REPO_ROOT / "experiments" / "results.csv"
RESULTS_FIELDS = [
    "timestamp",
    "git_commit",
    "config_year",
    "model",
    "backtest_mode",
    "game_set",
    "mean_brier",
    "mean_brier_M",
    "mean_brier_W",
    "per_season_brier",
]


ALL_GAMES = "all"
NO_FIRST_FOUR = "no_first_four"
GAME_SETS = (ALL_GAMES, NO_FIRST_FOUR)
# Columns of a season_games frame that are not features. "margin" is a label: the score of
# the lower TeamID minus the score of the higher TeamID.
NON_FEATURES = ("y", "season", "play_in", "margin")


def play_in_mask(seeds: pd.DataFrame, tourney: pd.DataFrame) -> np.ndarray:
    """Return True for each First Four (play-in) game.

    A play-in game is between two teams with 4-character seeds of the same slot, such as
    W16a and W16b.
    """
    seed = dict(zip(zip(seeds.Season, seeds.TeamID, strict=True), seeds.Seed, strict=True))
    w = [seed.get(k, "") for k in zip(tourney.Season, tourney.WTeamID, strict=True)]
    lo = [seed.get(k, "") for k in zip(tourney.Season, tourney.LTeamID, strict=True)]
    return np.array(
        [len(a) == 4 and len(b) == 4 and a[:3] == b[:3] for a, b in zip(w, lo, strict=True)],
        dtype=bool,
    )


def season_games(
    raw: RawData, season: int, cutoff: int, builders, ranking_cutoff: int | None = None
) -> pd.DataFrame:
    """Pair features and labels for the tournament games of one season.

    The features come from the pre-cutoff snapshot. The labels come from the tournament results.
    The column `play_in` marks First Four games. The column `margin` is the point margin of
    the lower TeamID. It is a label, like `y`, and never a feature.
    """
    snap = make_snapshot(raw, season, cutoff, ranking_cutoff)
    team_feats = build_team_features(snap, builders)
    t = raw.tourney[raw.tourney.Season == season]
    low = np.minimum(t.WTeamID, t.LTeamID).to_numpy()
    high = np.maximum(t.WTeamID, t.LTeamID).to_numpy()
    x = pair_features(team_feats, low, high)
    x["y"] = (t.WTeamID.to_numpy() == low).astype(int)
    sign = np.where(x["y"].to_numpy() == 1, 1, -1)
    x["margin"] = sign * (t.WScore - t.LScore).to_numpy()
    x["season"] = season
    x["play_in"] = play_in_mask(raw.seeds, t)
    return x


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


FORWARD = "forward"
LOSO = "loso"
MODES = (FORWARD, LOSO)


def check_train_seasons(train_seasons, score_season: int, mode: str = FORWARD) -> None:
    """Raise LeakError if the training seasons break the rule of `mode` for season S."""
    seasons = {int(s) for s in train_seasons}
    if score_season in seasons:
        raise LeakError(f"Fold {score_season}: training rows include season {score_season}.")
    later = sorted(s for s in seasons if s > score_season)
    if mode != LOSO and later:
        raise LeakError(f"Fold {score_season}: forward-only training includes seasons {later}.")


def train_rows(data: pd.DataFrame, score_season: int, mode: str = FORWARD) -> pd.DataFrame:
    """Return the training rows for the fold that scores `score_season`.

    Raise LeakError if a row from season S is in the result. In forward mode, also raise
    LeakError if a row from a season after S is in the result.
    """
    if mode == FORWARD:
        train = data[data.season < score_season]
    elif mode == LOSO:
        train = data[data.season != score_season]
    else:
        raise ValueError(f"Unknown backtest mode {mode!r}. Use one of {MODES}.")
    check_train_seasons(train.season, score_season, mode)
    return train


def fit_model(model_factory, train: pd.DataFrame, feat_cols: list[str]):
    """Fit a new model on the training rows.

    A model with `uses_margin = True` also gets the point-margin label of the training rows.
    A model with `uses_season = True` also gets the season of each training row. The season
    is a fold label for nested validation inside the training rows, never a feature.
    """
    m = model_factory()
    kwargs = {}
    if getattr(m, "uses_margin", False):
        kwargs["margin"] = train.margin.to_numpy()
    if getattr(m, "uses_season", False):
        kwargs["season"] = train.season.to_numpy()
    return m.fit(train[feat_cols], train.y.to_numpy(), **kwargs)


def fit_and_predict(
    model_factory, data: pd.DataFrame, score_season: int, mode: str, game_set: str = ALL_GAMES
) -> pd.DataFrame | None:
    """Fit one fold and return season, y and p of each scored game.

    Return None if the fold has no rows to fit.

    With game_set NO_FIRST_FOUR, the score leaves out First Four games. Training uses all games.
    """
    test = data[data.season == score_season]
    if game_set == NO_FIRST_FOUR:
        test = test[~test.play_in]
    train = train_rows(data, score_season, mode)
    if test.empty or train.empty:
        return None
    feat_cols = [c for c in data.columns if c not in NON_FEATURES]
    m = fit_model(model_factory, train, feat_cols)
    p = np.asarray(m.predict(test[feat_cols]), dtype=float)
    return pd.DataFrame({"season": score_season, "y": test.y.to_numpy(), "p": p})


def backtest(
    cfg: CompetitionConfig,
    raws: dict[str, RawData],
    model_factory,
    mode: str = FORWARD,
    holdout_season: int | None = None,
    game_set: str = ALL_GAMES,
    last_season: int | None = None,
) -> dict:
    """Return the Brier score per gender and season.

    With no `holdout_season`, score each backtest season. In forward mode, the first
    backtest season has no earlier training season, so it gets no score.
    With `holdout_season` S, score only S. Train on the backtest seasons before S.
    The features of S come from the pre-cutoff snapshot of S, as for every season.
    With game_set NO_FIRST_FOUR, the scores leave out First Four games.
    With `last_season` L, drop every backtest season after L before any feature is built.
    The result also holds `preds`: one frame per gender with season, y and p of each scored
    game, in the row order of the tournament results.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown backtest mode {mode!r}. Use one of {MODES}.")
    if game_set not in GAME_SETS:
        raise ValueError(f"Unknown game set {game_set!r}. Use one of {GAME_SETS}.")
    pool = cfg.backtest_seasons()
    if last_season is not None:
        if holdout_season is not None:
            raise ValueError("Use holdout_season or last_season, not both.")
        pool = [s for s in pool if s <= last_season]
        if not pool:
            raise ValueError(f"No backtest season is at or before last_season {last_season}.")
    scored = pool
    if holdout_season is not None:
        if mode != FORWARD:
            raise ValueError("A holdout season works only in forward mode.")
        earlier = [s for s in pool if s < holdout_season]
        if not earlier:
            raise ValueError(
                f"No backtest season comes before holdout season {holdout_season}. "
                "The model has no data to train on."
            )
        scored = [holdout_season]
        pool = earlier + [holdout_season]
    scores: dict[str, dict[int, float]] = {}
    unscored: dict[str, list[int]] = {}
    preds: dict[str, pd.DataFrame] = {}
    name = model_factory().name
    for gender, raw in raws.items():
        if holdout_season is not None and not (raw.tourney.Season == holdout_season).any():
            raise ValueError(
                f"The {gender} data has no tournament results for season {holdout_season}."
            )
        factory = gender_factory(model_factory, gender)
        builders = factory().builders
        frames = [
            season_games(raw, s, cfg.selection_sunday_cutoff, builders, cfg.first_tournament_daynum)
            for s in pool
        ]
        data = pd.concat(frames, ignore_index=True)
        scores[gender] = {}
        unscored[gender] = []
        folds = []
        for s in scored:
            fold = fit_and_predict(factory, data, s, mode, game_set)
            if fold is None:
                unscored[gender].append(s)
            else:
                scores[gender][s] = brier(fold.p, fold.y)
                folds.append(fold)
        if folds:
            preds[gender] = pd.concat(folds, ignore_index=True)
    return {
        "model": name,
        "mode": mode,
        "game_set": game_set,
        "scores": scores,
        "unscored": unscored,
        "preds": preds,
    }


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Compare two `preds` frames of `backtest` on identical games. Negative: a is better.

    Return the Brier difference a - b per season, their mean, and a 95% interval. The
    bootstrap draws games with replacement inside each season, then takes the mean over
    seasons, as `summarize` does. Raise ValueError if the games differ.
    """
    if not a[["season", "y"]].equals(b[["season", "y"]]):
        raise ValueError("The two prediction frames do not hold the same games.")
    d = pd.Series(((a.p - a.y) ** 2 - (b.p - b.y) ** 2).to_numpy(), index=a.season.to_numpy())
    rng = np.random.default_rng(seed)
    groups = {int(s): g.to_numpy() for s, g in d.groupby(level=0)}
    draws = [rng.choice(g, (n_boot, len(g))).mean(axis=1) for g in groups.values()]
    low, high = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
    per_season = {s: float(g.mean()) for s, g in groups.items()}
    return {
        "per_season": per_season,
        "diff": float(np.mean(list(per_season.values()))),
        "low": float(low),
        "high": float(high),
        "games": len(d),
    }


def tune_elo_params(cfg: CompetitionConfig, raws: dict[str, RawData], grid) -> dict:
    """Rank Elo parameter sets per gender on the snapshot of the first backtest season.

    The tuning uses only seasons before the first backtest season, so no scored fold
    and no later season affects the choice. Return {gender: [(params, log loss), ...]}.
    """
    from mmlm.ratings import tune_elo

    first = cfg.backtest_seasons()[0]
    return {
        g: tune_elo(make_snapshot(raw, first, cfg.selection_sunday_cutoff), grid)
        for g, raw in raws.items()
    }


def unscored_lines(result: dict) -> list[str]:
    """Return one line per season that the backtest did not score, with the reason."""
    return [
        f"{g} {s}: no score, because no earlier season has training rows."
        for g, seasons in result.get("unscored", {}).items()
        for s in seasons
    ]


def summarize(result: dict) -> dict:
    scores = result["scores"]
    per_gender = {g: float(np.mean(list(v.values()))) for g, v in scores.items() if v}
    all_vals = [x for v in scores.values() for x in v.values()]
    return {
        "mean_brier": float(np.mean(all_vals)),
        **{f"mean_brier_{g}": per_gender.get(g, float("nan")) for g in ("M", "W")},
    }


# The harness writes this tracked file on every run. A change to it alone does not make a
# run dirty, so that a run after an earlier logged run keeps a clean commit.
LOG_PATHS = ("experiments/results.csv",)


def git_commit(repo: Path = REPO_ROOT) -> str:
    """Return the short HEAD SHA. Add '-dirty' if tracked files other than LOG_PATHS changed."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True
        ).stdout.strip()
        excludes = [f":(exclude){p}" for p in LOG_PATHS]
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", *excludes],
            cwd=repo,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return (sha or "uncommitted") + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def log_result(cfg: CompetitionConfig, result: dict, path: Path = RESULTS_CSV) -> dict:
    """Append one row to the experiment log and return the row.

    Raise ValueError if the result has no score. The log never gets a NaN mean_brier.
    """
    if not any(result["scores"].values()):
        raise ValueError("The backtest result has no score. Nothing was written to the log.")
    summary = summarize(result)
    if np.isnan(summary["mean_brier"]):
        raise ValueError("The mean Brier score is NaN. Nothing was written to the log.")
    per_season = {f"{g}{s}": round(v, 5) for g, d in result["scores"].items() for s, v in d.items()}
    row = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_year": cfg.year,
        "model": result["model"],
        "backtest_mode": result.get("mode", FORWARD),
        "game_set": result.get("game_set", ALL_GAMES),
        **{k: round(v, 5) for k, v in summary.items()},
        "per_season_brier": json.dumps(per_season),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
