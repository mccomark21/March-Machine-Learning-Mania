"""Tests for the rating feature builders in mmlm.ratings."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.harness import backtest
from mmlm.models import MODELS
from mmlm.ratings import (
    ELO_MEAN,
    EloParams,
    elo_carryover,
    margin_rating,
    massey_aggregate,
    run_elo,
    tune_elo,
)
from mmlm.snapshot import make_snapshot


def test_elo_carryover_ignores_tourney_and_post_cutoff_rows_of_season(raws, cfg):
    raw = raws["M"]
    season, cutoff = 2019, cfg.selection_sunday_cutoff
    before = elo_carryover(make_snapshot(raw, season, cutoff))
    # Flip every tournament result of S and every post-cutoff game of S.
    t = raw.tourney.copy()
    cur = t.Season == season
    t.loc[cur, ["WTeamID", "LTeamID"]] = t.loc[cur, ["LTeamID", "WTeamID"]].to_numpy()
    rs = raw.regular_season.copy()
    late = (rs.Season == season) & (rs.DayNum >= cutoff)
    rs.loc[late, ["WTeamID", "LTeamID"]] = rs.loc[late, ["LTeamID", "WTeamID"]].to_numpy()
    changed = dataclasses.replace(raw, tourney=t, regular_season=rs)
    after = elo_carryover(make_snapshot(changed, season, cutoff))
    pd.testing.assert_frame_equal(before.sort_index(), after.sort_index())


def test_elo_carryover_uses_earlier_tourney_games(raws, cfg):
    raw = raws["M"]
    season, cutoff = 2019, cfg.selection_sunday_cutoff
    before = elo_carryover(make_snapshot(raw, season, cutoff))
    t = raw.tourney.copy()
    prev = t.Season == season - 1
    t.loc[prev, ["WTeamID", "LTeamID"]] = t.loc[prev, ["LTeamID", "WTeamID"]].to_numpy()
    after = elo_carryover(make_snapshot(dataclasses.replace(raw, tourney=t), season, cutoff))
    assert not np.allclose(before.sort_index().elo_c, after.sort_index().elo_c)


def test_run_elo_regresses_to_mean_between_seasons():
    games = pd.DataFrame(
        {
            "Season": [1, 2],
            "DayNum": [10, 10],
            "WTeamID": [1, 3],
            "WScore": [80, 70],
            "LTeamID": [2, 4],
            "LScore": [60, 60],
            "WLoc": ["N", "N"],
        }
    )
    p = EloParams(k=20, carryover=0.5, home_adv=0)
    one, _ = run_elo(games.iloc[:1], p)
    two, probs = run_elo(games, p)
    assert two[1] - ELO_MEAN == pytest.approx(0.5 * (one[1] - ELO_MEAN))
    assert probs[0] == pytest.approx(0.5)


def test_run_elo_bigger_margin_moves_more():
    base = {"Season": [1], "DayNum": [1], "WTeamID": [1], "LTeamID": [2], "WLoc": ["N"]}
    small, _ = run_elo(pd.DataFrame({**base, "WScore": [61], "LScore": [60]}), EloParams())
    big, _ = run_elo(pd.DataFrame({**base, "WScore": [90], "LScore": [60]}), EloParams())
    assert big[1] > small[1] > ELO_MEAN


def test_tune_elo_uses_only_past_seasons(raws, cfg):
    snap = make_snapshot(raws["M"], 2019, cfg.selection_sunday_cutoff)
    grid = [EloParams(k=10), EloParams(k=30)]
    res = tune_elo(snap, grid, eval_seasons=3)
    assert len(res) == 2 and res[0][1] <= res[1][1]
    # A change to season S must not change the tuning result.
    raw = raws["M"]
    rs = raw.regular_season.copy()
    rs.loc[rs.Season == 2019, "WScore"] += 50
    snap2 = make_snapshot(
        dataclasses.replace(raw, regular_season=rs), 2019, cfg.selection_sunday_cutoff
    )
    assert tune_elo(snap2, grid, eval_seasons=3) == res


def test_margin_rating_orders_teams_by_strength(cfg):
    games = pd.DataFrame(
        {
            "Season": [2019] * 3,
            "DayNum": [10, 11, 12],
            "WTeamID": [1, 2, 1],
            "WScore": [80, 75, 90],
            "LTeamID": [2, 3, 3],
            "LScore": [70, 70, 70],
            "WLoc": ["N", "N", "N"],
            "NumOT": [0, 0, 0],
        }
    )
    seeds = pd.DataFrame({"Season": [2019], "Seed": ["W01"], "TeamID": [1]})
    from mmlm.data import RawData

    raw = RawData(gender="M", regular_season=games, tourney=games.iloc[:0], seeds=seeds)
    r = margin_rating(make_snapshot(raw, 2019, cfg.selection_sunday_cutoff)).margin_rating
    assert r[1] > r[2] > r[3]
    assert r.mean() == pytest.approx(0.0)


def _massey_raw(raws, rows):
    m = pd.DataFrame(
        rows, columns=["Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"]
    )
    return dataclasses.replace(raws["M"], massey=m)


def test_massey_aggregate_uses_last_pre_cutoff_rank(raws, cfg):
    raw = _massey_raw(
        raws,
        [
            (2019, 120, "POM", 1101, 50),
            (2019, 133, "POM", 1101, 4),
            (2019, 140, "POM", 1101, 300),  # Post-cutoff: the snapshot drops it.
            (2019, 133, "MOR", 1101, 16),
            (2019, 133, "XXX", 1101, 300),  # Not in MASSEY_SYSTEMS.
        ],
    )
    snap = make_snapshot(raw, 2019, cfg.selection_sunday_cutoff, cfg.first_tournament_daynum)
    out = massey_aggregate(snap)
    assert out.loc[1101, "massey_mean"] == pytest.approx((np.log(4) + np.log(16)) / 2)


def test_massey_aggregate_empty_without_rankings(raws, cfg):
    snap = make_snapshot(raws["W"], 2019, cfg.selection_sunday_cutoff)
    assert massey_aggregate(snap).empty


@pytest.mark.parametrize("name", [n for n in MODELS if n.startswith("ratings")])
def test_rating_models_run_in_harness(raws, cfg, name):
    result = backtest(cfg, raws, MODELS[name])
    assert result["model"].startswith(("ratings_lr_", "ratings_v2_"))
    assert all(0.0 <= v <= 1.0 for d in result["scores"].values() for v in d.values())
