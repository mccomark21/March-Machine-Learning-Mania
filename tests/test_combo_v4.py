"""Tests for combo_v4: new ratings, overtime scaling, nested decay and elimination."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.combo_v4 import (
    NestedSymLogistic,
    colley_rating,
    decay_weights,
    glm_quality,
    grouped,
    margin_rating_ot,
    srs_rating,
)
from mmlm.data import RawData
from mmlm.harness import backtest
from mmlm.models import MODELS, V4_IDEAS, SeedAvgMarginModel, combo_v4, combo_v4_variant
from mmlm.snapshot import make_snapshot

COLS = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"]


def _snap(games):
    rs = pd.DataFrame(games, columns=COLS)
    raw = RawData(
        gender="M",
        regular_season=rs,
        tourney=rs.iloc[:0],
        seeds=pd.DataFrame(columns=["Season", "Seed", "TeamID"]),
    )
    return make_snapshot(raw, 2020, 133)


def test_ratings_order_teams_and_ignore_post_cutoff_games():
    games = [
        (2020, 10, 1, 80, 2, 70, "N", 0),
        (2020, 11, 2, 80, 3, 70, "N", 0),
        (2020, 12, 1, 80, 3, 60, "N", 0),
        (2020, 140, 3, 99, 1, 40, "N", 0),  # After the cutoff: ignored.
    ]
    snap = _snap(games)
    for builder, col in (
        (glm_quality, "glm_quality"),
        (srs_rating, "srs"),
        (colley_rating, "colley"),
    ):
        r = builder(snap)[col]
        assert r[1] > r[2] > r[3], col


def test_colley_of_one_game():
    # One win: C = [[3, -1], [-1, 3]], b = [1.5, 0.5], so r = [0.625, 0.375].
    r = colley_rating(_snap([(2020, 10, 1, 70, 2, 60, "N", 0)])).colley
    np.testing.assert_allclose(r.loc[[1, 2]].to_numpy(), [0.625, 0.375])


def test_margin_rating_ot_scales_overtime_margins():
    plain = margin_rating_ot(_snap([(2020, 10, 1, 70, 2, 60, "N", 0)])).margin_rating_ot
    ot = margin_rating_ot(_snap([(2020, 10, 1, 70, 2, 60, "N", 2)])).margin_rating_ot
    # Two overtime periods: 50 minutes, so the margin is 10 * 40 / 50 = 8.
    np.testing.assert_allclose(ot[1] / plain[1], 0.8)


def test_decay_weights():
    w = decay_weights(np.array([2019, 2018]), 2020, 0.5)
    np.testing.assert_allclose(w, np.exp([-0.5, -1.0]))


def _season_data(rng, seasons, n=200):
    season = np.repeat(seasons, n)
    good = rng.normal(size=len(season))
    noise = rng.normal(size=len(season))
    y = (good + 0.3 * rng.normal(size=len(season)) > 0).astype(int)
    x = pd.DataFrame({"good__a_diff": good, "noise__b_diff": noise})
    return x, y, season


def test_nested_sym_logistic_drops_a_noise_group():
    rng = np.random.default_rng(0)
    x, y, season = _season_data(rng, [2015, 2016, 2017, 2018, 2019])

    def good(snap):
        return None

    def noise(snap):
        return None

    m = NestedSymLogistic(name="t", builders=[good, noise], rates=(0.0, 0.2), eliminate=True)
    m.fit(x, y, season)
    assert m.groups_ == ["good"]
    assert m.rate_ in (0.0, 0.2)
    p = m.predict(x)
    # Symmetric: negated features give 1 - p.
    np.testing.assert_allclose(m.predict(-x) + p, 1.0, atol=1e-12)


def test_grouped_prefixes_columns():
    b = grouped(glm_quality, "glm_quality")
    snap = _snap([(2020, 10, 1, 70, 2, 60, "N", 0)])
    assert list(b(snap).columns) == ["glm_quality__glm_quality"]


def test_seed_average_is_antisymmetric():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=300)})
    margin = 10 * x.a.to_numpy() + rng.normal(size=300)
    y = (margin > 0).astype(int)
    m = SeedAvgMarginModel(name="t", builders=[], calibration="logistic", n_seeds=3)
    m.fit(x, y, margin)
    assert len(m._reg.regs) == 3
    np.testing.assert_allclose(m.predict(x) + m.predict(-x), 1.0, atol=1e-9)


def test_unknown_idea_raises():
    with pytest.raises(ValueError, match="Unknown combo_v4 ideas"):
        combo_v4_variant("x", {"nope"})


def test_combo_v4_runs_forward_backtest(cfg, raws):
    assert "combo_v4" in MODELS
    assert all(f"combo_v4_no_{k}" in MODELS for k in V4_IDEAS)
    first = cfg.backtest["first_season"]
    short = {**cfg.backtest, "last_season": first + 3, "skip_seasons": []}
    result = backtest(dataclasses.replace(cfg, backtest=short), raws, combo_v4)
    for g in ("M", "W"):
        vals = list(result["scores"][g].values())
        assert vals and all(0.0 <= v <= 1.0 for v in vals)
