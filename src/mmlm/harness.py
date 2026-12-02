"""Leave-one-season-out backtest. Scores Brier on actual NCAA tournament games."""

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
from mmlm.snapshot import make_snapshot

RESULTS_CSV = REPO_ROOT / "experiments" / "results.csv"
RESULTS_FIELDS = [
    "timestamp",
    "git_commit",
    "config_year",
    "model",
    "mean_brier",
    "mean_brier_M",
    "mean_brier_W",
    "per_season_brier",
]


def season_games(raw: RawData, season: int, cutoff: int, builders) -> pd.DataFrame:
    """Pair features and labels for the tournament games of one season.

    The features come from the pre-cutoff snapshot. The labels come from the tournament results.
    """
    snap = make_snapshot(raw, season, cutoff)
    team_feats = build_team_features(snap, builders)
    t = raw.tourney[raw.tourney.Season == season]
    low = np.minimum(t.WTeamID, t.LTeamID).to_numpy()
    high = np.maximum(t.WTeamID, t.LTeamID).to_numpy()
    x = pair_features(team_feats, low, high)
    x["y"] = (t.WTeamID.to_numpy() == low).astype(int)
    x["season"] = season
    return x


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def backtest(cfg: CompetitionConfig, raws: dict[str, RawData], model_factory) -> dict:
    """Return the Brier score per gender and season. Each fold trains on all other seasons."""
    seasons = cfg.backtest_seasons()
    scores: dict[str, dict[int, float]] = {}
    name = model_factory().name
    for gender, raw in raws.items():
        builders = model_factory().builders
        frames = [season_games(raw, s, cfg.selection_sunday_cutoff, builders) for s in seasons]
        data = pd.concat(frames, ignore_index=True)
        feat_cols = [c for c in data.columns if c not in ("y", "season")]
        scores[gender] = {}
        for s in seasons:
            train, test = data[data.season != s], data[data.season == s]
            if test.empty:
                continue
            m = model_factory().fit(train[feat_cols], train.y.to_numpy())
            scores[gender][s] = brier(m.predict(test[feat_cols]), test.y.to_numpy())
    return {"model": name, "scores": scores}


def summarize(result: dict) -> dict:
    scores = result["scores"]
    per_gender = {g: float(np.mean(list(v.values()))) for g, v in scores.items() if v}
    all_vals = [x for v in scores.values() for x in v.values()]
    return {
        "mean_brier": float(np.mean(all_vals)),
        **{f"mean_brier_{g}": per_gender.get(g, float("nan")) for g in ("M", "W")},
    }


def git_commit() -> str:
    """Return the short HEAD SHA. Add '-dirty' if tracked files have changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return (sha or "uncommitted") + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def log_result(cfg: CompetitionConfig, result: dict, path: Path = RESULTS_CSV) -> dict:
    """Append one row to the experiment log and return the row."""
    summary = summarize(result)
    per_season = {f"{g}{s}": round(v, 5) for g, d in result["scores"].items() for s, v in d.items()}
    row = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_year": cfg.year,
        "model": result["model"],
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
