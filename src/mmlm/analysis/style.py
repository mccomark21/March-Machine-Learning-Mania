"""Per-season comparison of two model styles on forward-only backtest predictions.

The functions here answer "in which seasons does model A beat model B, and why". They use
only backtest seasons. Each prediction for season S comes from a fit on seasons before S.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mmlm.config import CompetitionConfig
from mmlm.data import RawData
from mmlm.harness import NON_FEATURES, fit_model, season_games, train_rows
from mmlm.snapshot import make_snapshot
from mmlm.womens import gender_factory


def _seed_map(raw: RawData, season: int) -> pd.Series:
    s = raw.seeds[raw.seeds.Season == season]
    return pd.Series(s.Seed.str[1:3].astype(int).to_numpy(), index=s.TeamID.to_numpy())


def oof_predictions(
    cfg: CompetitionConfig, raws: dict[str, RawData], model_factory
) -> pd.DataFrame:
    """Return one row per scored tournament game with the forward-only prediction.

    Columns: gender, season, low, high (TeamIDs), y (1 if low won), p (p that low wins),
    seed_low, seed_high, play_in. The fit for season S uses only seasons before S.
    """
    out = []
    pool = cfg.backtest_seasons()
    for gender, raw in raws.items():
        factory = gender_factory(model_factory, gender)
        builders = factory().builders
        frames = [
            season_games(raw, s, cfg.selection_sunday_cutoff, builders, cfg.first_tournament_daynum)
            for s in pool
        ]
        data = pd.concat(frames, ignore_index=True)
        feat_cols = [c for c in data.columns if c not in NON_FEATURES]
        for s in pool[1:]:
            test = data[data.season == s]
            train = train_rows(data, s)
            if test.empty or train.empty:
                continue
            m = fit_model(factory, train, feat_cols)
            t = raw.tourney[raw.tourney.Season == s]
            low = np.minimum(t.WTeamID, t.LTeamID).to_numpy()
            high = np.maximum(t.WTeamID, t.LTeamID).to_numpy()
            seed = _seed_map(raw, s)
            out.append(
                pd.DataFrame(
                    {
                        "gender": gender,
                        "season": s,
                        "low": low,
                        "high": high,
                        "y": test.y.to_numpy(),
                        "p": np.asarray(m.predict(test[feat_cols]), dtype=float),
                        "seed_low": seed.reindex(low).to_numpy(),
                        "seed_high": seed.reindex(high).to_numpy(),
                        "play_in": test.play_in.to_numpy(),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def seed_upset_rate(df: pd.DataFrame) -> float:
    """Share of games with unequal seeds that the team with the worse (higher) seed won."""
    d = df[df.seed_low != df.seed_high]
    if d.empty:
        return float("nan")
    low_better = d.seed_low < d.seed_high
    return float(np.mean(np.where(low_better, d.y == 0, d.y == 1)))


def model_upset_rate(p: np.ndarray, y: np.ndarray) -> float:
    """Share of games won by the team the model rated weaker. Games with p = 0.5 are left out."""
    p, y = np.asarray(p), np.asarray(y)
    keep = p != 0.5
    if not keep.any():
        return float("nan")
    return float(np.mean((p[keep] > 0.5) != (y[keep] == 1)))


def sharpness(p: np.ndarray) -> float:
    """Mean |p - 0.5|. A higher value means more confident predictions."""
    return float(np.mean(np.abs(np.asarray(p) - 0.5)))


def reliability(p: np.ndarray, y: np.ndarray, edges=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)):
    """Reliability bins on the favourite's side. Each game is folded so that p >= 0.5.

    Return a frame with one row per bin: n, mean predicted p, and observed win rate.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    fav = np.where(p >= 0.5, p, 1 - p)
    won = np.where(p >= 0.5, y, 1 - y)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (fav >= lo) & (fav < hi)
        rows.append(
            {
                "bin": f"{lo:.1f}-{min(hi, 1.0):.1f}",
                "n": int(m.sum()),
                "pred": float(fav[m].mean()) if m.any() else float("nan"),
                "obs": float(won[m].mean()) if m.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sharpen(p: np.ndarray, a) -> np.ndarray:
    """Return sigmoid(a * logit(p)). With a > 1 the predictions get sharper. a = 1 is a no-op."""
    return 1.0 / (1.0 + np.exp(-np.asarray(a) * _logit(p)))


SHARPEN_GRID = np.round(np.arange(0.5, 2.51, 0.05), 2)


def fit_sharpen(p: np.ndarray, y: np.ndarray, grid=SHARPEN_GRID) -> float:
    """Return the slope a on `grid` with the lowest Brier score of sharpen(p, a)."""
    y = np.asarray(y, dtype=float)
    scores = [np.mean((sharpen(p, a) - y) ** 2) for a in grid]
    return float(grid[int(np.argmin(scores))])


def forward_sharpen(df: pd.DataFrame) -> pd.DataFrame:
    """Add the columns `a` and `p_sharp`. The slope for season S is fit on seasons before S.

    The fit is per gender. The first scored season has no earlier predictions, so a = 1.
    """
    out = df.copy()
    out["a"] = 1.0
    for g in out.gender.unique():
        for s in sorted(out[out.gender == g].season.unique()):
            past = out[(out.gender == g) & (out.season < s)]
            if not past.empty:
                out.loc[(out.gender == g) & (out.season == s), "a"] = fit_sharpen(past.p, past.y)
    out["p_sharp"] = sharpen(out.p.to_numpy(), out.a.to_numpy())
    return out


def season_table(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per gender and season: Brier, sharpness, and model upset rate per model.

    `preds` maps a model label to its `oof_predictions` frame. The frames must hold the
    same games in the same order. The seed upset rate comes from the first frame.
    """
    labels = list(preds)
    base = preds[labels[0]]
    rows = []
    for (g, s), d in base.groupby(["gender", "season"]):
        row = {"gender": g, "season": s, "n": len(d), "seed_upset": seed_upset_rate(d)}
        for lab in labels:
            e = preds[lab].loc[d.index]
            if not (e.y.to_numpy() == d.y.to_numpy()).all():
                raise ValueError(
                    f"The frame {lab!r} does not hold the same games as {labels[0]!r}."
                )
            row[f"brier_{lab}"] = float(np.mean((e.p - e.y) ** 2))
            row[f"sharp_{lab}"] = sharpness(e.p)
            row[f"upset_{lab}"] = model_upset_rate(e.p, e.y)
        rows.append(row)
    return pd.DataFrame(rows)


def top_seed_dominance(raw: RawData, season: int, cutoff: int) -> dict[str, float]:
    """Pre-tournament measures of how far the top seeds stand above the rest of the field.

    All values come from the pre-cutoff regular season of S and the seeds. Both are known
    before the first tournament game.
    - top_margin: mean point margin per game of seeds 1-4.
    - gap_margin: top_margin minus the mean margin per game of seeds 5-12.
    - top_winpct: win share of seeds 1-4.
    """
    snap = make_snapshot(raw, season, cutoff)
    g = snap.regular_season
    margin = (g.WScore - g.LScore).to_numpy()
    rows = pd.DataFrame(
        {
            "TeamID": np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()]),
            "margin": np.concatenate([margin, -margin]),
            "win": np.concatenate([np.ones(len(g)), np.zeros(len(g))]),
        }
    )
    team = rows.groupby("TeamID")[["margin", "win"]].mean()
    seed = _seed_map(raw, season)
    team = team.reindex(seed.index).assign(seed=seed.to_numpy())
    top, mid = team[team.seed <= 4], team[(team.seed >= 5) & (team.seed <= 12)]
    return {
        "top_margin": float(top.margin.mean()),
        "gap_margin": float(top.margin.mean() - mid.margin.mean()),
        "top_winpct": float(top.win.mean()),
    }
