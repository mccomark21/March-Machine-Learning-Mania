"""Tests for the women's features and models in mmlm.womens."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from mmlm.harness import backtest
from mmlm.models import MODELS, ratings_model
from mmlm.snapshot import SeasonSnapshot, make_snapshot
from mmlm.womens import (
    CalibratedLogistic,
    gender_factory,
    recency_margin_rating,
    schedule_strength,
)

WOMENS = [k for k in MODELS if k.startswith("womens_")]


def _flip_tourney_and_late_games(raw, season, cutoff):
    t = raw.tourney.copy()
    cur = t.Season == season
    t.loc[cur, ["WTeamID", "LTeamID"]] = t.loc[cur, ["LTeamID", "WTeamID"]].to_numpy()
    rs = raw.regular_season.copy()
    late = (rs.Season == season) & (rs.DayNum >= cutoff)
    rs.loc[late, ["WTeamID", "LTeamID"]] = rs.loc[late, ["LTeamID", "WTeamID"]].to_numpy()
    return dataclasses.replace(raw, tourney=t, regular_season=rs)


def test_builders_ignore_tourney_and_post_cutoff_games(raws, cfg):
    raw, season, cutoff = raws["W"], 2019, cfg.selection_sunday_cutoff
    changed = _flip_tourney_and_late_games(raw, season, cutoff)
    for b in (recency_margin_rating, schedule_strength):
        before = b(make_snapshot(raw, season, cutoff)).sort_index()
        after = b(make_snapshot(changed, season, cutoff)).sort_index()
        pd.testing.assert_frame_equal(before, after)


def test_recency_rating_weights_late_games_more():
    games = pd.DataFrame(
        {
            "Season": [1, 1],
            "DayNum": [10, 100],
            "WTeamID": [1, 2],
            "WScore": [80, 80],
            "LTeamID": [2, 1],
            "LScore": [60, 60],
            "WLoc": ["N", "N"],
        }
    )
    empty = games.iloc[:0]
    seeds = pd.DataFrame(columns=["Season", "Seed", "TeamID"])
    snap = SeasonSnapshot(1, "W", 133, games, seeds, empty, empty)
    r = recency_margin_rating(snap, half_life=10.0).margin_rating_rw
    # Team 2 won the late game, so team 2 rates higher.
    assert r[2] > r[1]


def test_calibrated_logistic_is_symmetric_and_fits_slope():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"d": rng.normal(size=400)})
    y = (x.d + rng.normal(scale=0.3, size=400) > 0).astype(int).to_numpy()
    m = CalibratedLogistic(name="t", builders=[]).fit(x, y)
    p, q = m.predict(x), m.predict(-x)
    np.testing.assert_allclose(p + q, 1.0, atol=1e-9)
    assert m.slope > 0 and m.C in m.c_grid


def test_womens_models_keep_the_mens_ratings_model(raws, cfg):
    for key in WOMENS:
        men = gender_factory(MODELS[key], "M")()
        assert men.name == ratings_model().name
        women = gender_factory(MODELS[key], "W")()
        assert isinstance(women, CalibratedLogistic)
        assert MODELS[key]().name.startswith("womens_")


def test_womens_backtest_men_scores_equal_ratings_lr_full(raws, cfg):
    a = backtest(cfg, raws, MODELS["womens_margin_cal"])
    b = backtest(cfg, raws, MODELS["ratings"])
    assert a["model"] == "womens_margin_cal"
    assert a["scores"]["M"] == b["scores"]["M"]
    assert all(0.0 <= v <= 1.0 for v in a["scores"]["W"].values())
