"""Tests of the player availability feature. Run: `python -m mmlm.analysis.availability`.

Prints the paired comparison with combo_v1, the number of tournament teams with a large
absence, and the late regular-season regression. It writes no file.
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import pandas as pd

from mmlm.availability import VARIANTS
from mmlm.config import load_config
from mmlm.data import RawData, load_raw
from mmlm.ratings import margin_rating
from mmlm.snapshot import make_snapshot

LARGE_ABSENCE = 0.10


def paired_bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, ...]:
    """Return the mean of `diff` and its 95% bootstrap interval over games."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, dtype=float)
    means = np.array([rng.choice(diff, len(diff)).mean() for _ in range(n)])
    return (float(diff.mean()), *(float(q) for q in np.quantile(means, [0.025, 0.975])))


def large_absences(raw: RawData, seasons, cutoff: int) -> pd.DataFrame:
    """Per season: seeded teams, teams with a known value, and teams with a large absence."""
    rows = []
    for s in seasons:
        snap = make_snapshot(raw, s, cutoff)
        v = VARIANTS["eff3"](snap).missing_share.reindex(snap.seeds.TeamID)
        big = int((v >= LARGE_ABSENCE).sum())
        rows.append((s, len(v), int(v.notna().sum()), int((v > 0).sum()), big))
    return pd.DataFrame(rows, columns=["season", "teams", "known", "above_0", "large"])


def late_games(raw: RawData, seasons, first_day: int, cutoff: int) -> pd.DataFrame:
    """One row per late game: margin, rating difference, home court, feature differences.

    The lower TeamID is the reference. Each row uses a snapshot with DayNum < game day.
    """
    raw = dataclasses.replace(raw, massey=None, regular_season_detailed=None)
    frames = []
    for s in seasons:
        rs = raw.regular_season
        season = dataclasses.replace(
            raw,
            regular_season=rs[rs.Season == s],
            player_box=raw.player_box[raw.player_box.Season == s],
        )
        for day in range(first_day, cutoff):
            g = season.regular_season[season.regular_season.DayNum == day]
            if g.empty:
                continue
            snap = make_snapshot(season, s, day)
            feats = margin_rating(snap)[["margin_rating"]]
            for k, build in VARIANTS.items():
                feats[k] = build(snap).missing_share
            sign = np.where(g.WTeamID < g.LTeamID, 1.0, -1.0)
            d = feats.reindex(g.WTeamID).to_numpy() - feats.reindex(g.LTeamID).to_numpy()
            f = pd.DataFrame(d * sign[:, None], columns=feats.columns)
            f["home"] = g.WLoc.map({"H": 1.0, "A": -1.0, "N": 0.0}).to_numpy() * sign
            f["margin"] = (g.WScore - g.LScore).to_numpy() * sign
            f["season"] = s
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


def absence_effect(d: pd.DataFrame, key: str, n: int = 1000, seed: int = 0) -> tuple[float, ...]:
    """Return points of margin per 0.10 of missing share, with a 95% interval over games."""
    d = d.dropna(subset=["margin_rating", key])
    x = d[["margin_rating", "home", key]].to_numpy(dtype=float)
    y = d.margin.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    def slope(i) -> float:
        return 0.1 * float(np.linalg.lstsq(x[i], y[i], rcond=None)[0][2])

    boot = [slope(rng.integers(0, len(y), len(y))) for _ in range(n)]
    return (len(y), slope(slice(None)), *(float(q) for q in np.quantile(boot, [0.025, 0.975])))


def main() -> None:
    from mmlm.analysis.style import oof_predictions
    from mmlm.models import MODELS

    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=["combo_avail"])
    p.add_argument("--first-day", type=int, default=100)
    p.add_argument("--skip-late", action="store_true")
    a = p.parse_args()
    cfg = load_config()
    raws = {g: load_raw(cfg, g) for g in cfg.genders}
    seasons = cfg.backtest_seasons()
    for g, raw in raws.items():
        print(g, "large absences (eff3)")
        print(large_absences(raw, seasons, cfg.selection_sunday_cutoff).to_string(index=False))
        if not a.skip_late:
            d = late_games(raw, seasons, a.first_day, cfg.selection_sunday_cutoff)
            for k in VARIANTS:
                print(g, k, "late games: n, points per 0.10, 95%", absence_effect(d, k))
    if not a.models:
        return
    base = oof_predictions(cfg, raws, MODELS["combo_v1"])
    for name in a.models:
        new = oof_predictions(cfg, raws, MODELS[name])
        keys = ["gender", "season", "low", "high", "y"]
        if not new[keys].equals(base[keys]):
            raise ValueError("The two models did not score the same games.")
        diff = (new.p - new.y) ** 2 - (base.p - base.y) ** 2
        for g, i in base.groupby("gender").groups.items():
            print(name, g, "games", len(i), "diff, 95%", paired_bootstrap(diff[i]))
            later = [j for j in i if base.season[j] > seasons[1]]
            print(name, g, f"after {seasons[1]}", len(later), paired_bootstrap(diff[later]))
            print(diff[i].groupby(base.season[i]).mean().round(5).to_dict())


if __name__ == "__main__":
    main()
