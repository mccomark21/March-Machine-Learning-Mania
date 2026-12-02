"""Tests for the tuned margin rating (ratings v2) and the nested logistic model."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.data import RawData
from mmlm.harness import backtest
from mmlm.models import MARGIN_VARIANTS, MODELS, NestedLogistic, margin_builder
from mmlm.ratings import MarginParams, margin_rating, margin_rating_v2
from mmlm.snapshot import make_snapshot


def _raw(games: pd.DataFrame) -> RawData:
    seeds = pd.DataFrame({"Season": [2019], "Seed": ["W01"], "TeamID": [1]})
    return RawData(gender="M", regular_season=games, tourney=games.iloc[:0], seeds=seeds)


def _games(rows):
    cols = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc"]
    g = pd.DataFrame(rows, columns=cols)
    return g.assign(NumOT=0)


def test_default_params_match_v1_margin_rating(raws, cfg):
    snap = make_snapshot(raws["M"], 2019, cfg.selection_sunday_cutoff)
    v1 = margin_rating(snap).margin_rating
    v2 = margin_rating_v2(snap, MarginParams(), "mr").mr
    np.testing.assert_allclose(v1.sort_index(), v2.sort_index())


@pytest.mark.parametrize("key", list(MARGIN_VARIANTS))
def test_variants_ignore_tourney_and_post_cutoff_rows_of_season(raws, cfg, key):
    raw = raws["M"]
    season, cutoff = 2019, cfg.selection_sunday_cutoff
    build = margin_builder(key)
    before = build(make_snapshot(raw, season, cutoff))
    t = raw.tourney.copy()
    cur = t.Season == season
    t.loc[cur, ["WTeamID", "LTeamID"]] = t.loc[cur, ["LTeamID", "WTeamID"]].to_numpy()
    rs = raw.regular_season.copy()
    late = (rs.Season == season) & (rs.DayNum >= cutoff)
    rs.loc[late, ["WTeamID", "LTeamID"]] = rs.loc[late, ["LTeamID", "WTeamID"]].to_numpy()
    changed = dataclasses.replace(raw, tourney=t, regular_season=rs)
    after = build(make_snapshot(changed, season, cutoff))
    pd.testing.assert_frame_equal(before.sort_index(), after.sort_index())


def test_half_life_gives_late_games_more_weight(cfg):
    # Team 1 wins by 10 early, team 2 wins by 10 late.
    games = _games([(2019, 10, 1, 80, 2, 70, "N"), (2019, 130, 2, 80, 1, 70, "N")])
    snap = make_snapshot(_raw(games), 2019, cfg.selection_sunday_cutoff)
    flat = margin_rating_v2(snap, MarginParams(), "mr").mr
    recent = margin_rating_v2(snap, MarginParams(half_life=20.0), "mr").mr
    assert flat[1] == pytest.approx(flat[2])
    assert recent[2] > recent[1]


def test_cap_limits_blowouts(cfg):
    games = _games([(2019, 10, 1, 120, 2, 60, "N")])
    snap = make_snapshot(_raw(games), 2019, cfg.selection_sunday_cutoff)
    small = margin_rating_v2(snap, MarginParams(cap=10.0, alpha=1e-6), "mr").mr
    assert small[1] - small[2] == pytest.approx(10.0, rel=1e-3)


def test_split_gives_offense_and_defense(cfg):
    # Team 1 scores a lot. Team 3 allows little.
    games = _games(
        [
            (2019, 10, 1, 90, 2, 70, "N"),
            (2019, 11, 3, 60, 2, 50, "N"),
            (2019, 12, 1, 75, 3, 70, "N"),
        ]
    )
    snap = make_snapshot(_raw(games), 2019, cfg.selection_sunday_cutoff)
    out = margin_rating_v2(snap, MarginParams(split=True, alpha=0.1), "mr")
    assert list(out.columns) == ["mr_off", "mr_def"]
    assert out.mr_off.idxmax() == 1
    assert out.mr_def.idxmax() == 3


def test_per_possession_without_box_scores_is_empty(raws, cfg):
    snap = make_snapshot(raws["M"], 2019, cfg.selection_sunday_cutoff)
    assert margin_rating_v2(snap, MarginParams(per_poss=True), "mr").empty


def test_nested_logistic_picks_the_informative_feature():
    rng = np.random.default_rng(0)
    n = 600
    season = np.repeat(np.arange(2010, 2016), n // 6)
    good = rng.normal(size=n)
    y = (good + rng.normal(0, 0.5, n) > 0).astype(int)
    x = pd.DataFrame({"good_diff": good, "noise_diff": rng.normal(size=n)})
    m = NestedLogistic(
        name="t", builders=[], candidates={"noise": ["noise_"], "good": ["good_"]}
    ).fit(x, y, season=season)
    assert m.choice[0] == "good"
    assert m.predict(x).shape == (n,)


def test_nested_model_never_sees_the_scored_season(raws, cfg, monkeypatch):
    seen = []
    orig = NestedLogistic.fit

    def spy(self, x, y, season):
        seen.append(set(season.tolist()))
        return orig(self, x, y, season)

    monkeypatch.setattr(NestedLogistic, "fit", spy)
    result = backtest(cfg, raws, MODELS["ratings_v2_nested"])
    # The harness fits the folds per gender, in season order.
    scored = [s for d in result["scores"].values() for s in d]
    assert seen and len(seen) == len(scored)
    for seasons, s in zip(seen, scored, strict=True):
        assert max(seasons) < s
